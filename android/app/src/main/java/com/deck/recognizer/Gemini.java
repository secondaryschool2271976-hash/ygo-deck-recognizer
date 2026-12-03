package com.deck.recognizer;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import android.util.Base64;

/** One call to the Gemini API: send the deck screenshot, get back the deck listing as text. */
public class Gemini {

    /** Told each time a busy server makes us wait, so the screen can say so. */
    public interface Status {
        void onRetry(int attempt, String model);
    }

    /** A failure worth trying again: the server is busy, not the request wrong. */
    static class Retryable extends Exception {
        Retryable(String message) {
            super(message);
        }
    }

    private static final int[] BACKOFF_MS = {4000, 12000};

    /**
     * Ask Gemini, waiting out a busy server: two more tries on the same model, then the same
     * on the other model from the picker. A 503 or a 429 means the model is overloaded right
     * now, which is exactly the case worth retrying; a 400 or 404 means the request or the
     * model name is wrong and retrying would only waste the user's time.
     */
    public static String ask(String apiKey, String model, byte[] image, Status status) throws Exception {
        String other = "gemini-3-flash-preview".equals(model) ? "gemini-3.8-flash" : "gemini-3-flash-preview";
        String[] models = {model, other};
        Exception last = null;
        for (int m = 0; m < models.length; m++) {
            for (int attempt = 0; attempt < BACKOFF_MS.length + 1; attempt++) {
                try {
                    return call(apiKey, models[m], image);
                } catch (Retryable e) {
                    last = e;
                    if (status != null) {
                        status.onRetry(attempt + 1, models[m]);
                    }
                    if (attempt < BACKOFF_MS.length) {
                        Thread.sleep(BACKOFF_MS[attempt]);
                    }
                }
            }
        }
        throw last == null ? new Exception("no answer") : last;
    }

    private static String call(String apiKey, String model, byte[] image) throws Exception {
        String endpoint = "https://generativelanguage.googleapis.com/v1beta/models/"
                + model + ":generateContent";
        String b64 = Base64.encodeToString(image, Base64.NO_WRAP);
        String prompt = "This is a screenshot of a Yu-Gi-Oh deck screen from a game. Read the "
                + "cards it shows and reply with JSON only, no prose, in this shape: "
                + "{\"main\": [\"Card Name\", ...], \"extra\": [\"Card Name\", ...], "
                + "\"side\": [\"Card Name\", ...]}. Give each card its English name exactly as "
                + "printed on the card, in reading order (left to right, top to bottom), and "
                + "repeat a card once for every copy you can see. The small deck in the box "
                + "labelled FUSION DECK is the extra deck. Use null for a slot you cannot read.";
        String body = "{\"contents\":[{\"parts\":[{\"text\":"
                + quote(prompt) + "},{\"inline_data\":{\"mime_type\":\"image/jpeg\",\"data\":\""
                + b64 + "\"}}]}]}";

        HttpURLConnection c = (HttpURLConnection) new URL(endpoint).openConnection();
        c.setRequestMethod("POST");
        c.setRequestProperty("Content-Type", "application/json");
        c.setRequestProperty("x-goog-api-key", apiKey);
        c.setConnectTimeout(20000);
        c.setReadTimeout(90000);
        c.setDoOutput(true);
        try (OutputStream os = c.getOutputStream()) {
            os.write(body.getBytes(StandardCharsets.UTF_8));
        }
        int code;
        try {
            code = c.getResponseCode();
        } catch (java.io.IOException e) {
            throw new Retryable(e.toString());
        }
        StringBuilder sb = new StringBuilder();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(
                code >= 400 ? c.getErrorStream() : c.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                sb.append(line);
            }
        }
        String text = sb.toString();
        if (code == 503 || code == 429 || code == 500 || code == 502 || code == 504) {
            throw new Retryable("HTTP " + code + ": " + shorten(text));
        }
        if (code >= 400) {
            throw new Exception("HTTP " + code + ": " + shorten(text));
        }
        String out = extractText(text);
        if (out.isEmpty()) {
            throw new Exception("empty answer: " + shorten(text));
        }
        return out;
    }

    /** Pull every "text" value out of a generateContent response, in order. */
    static String extractText(String text) {
        StringBuilder out = new StringBuilder();
        int from = 0;
        while (true) {
            int i = text.indexOf("\"text\":", from);
            if (i < 0) {
                break;
            }
            int q = text.indexOf('"', i + 7);
            if (q < 0) {
                break;
            }
            StringBuilder piece = new StringBuilder();
            for (int j = q + 1; j < text.length(); j++) {
                char ch = text.charAt(j);
                if (ch == '"') {
                    break;
                }
                if (ch == '\\' && j + 1 < text.length()) {
                    char n = text.charAt(++j);
                    if (n == 'n') {
                        piece.append('\n');
                    } else if (n == 't') {
                        piece.append('\t');
                    } else if (n == 'u') {
                        piece.append((char) Integer.parseInt(text.substring(j + 1, j + 5), 16));
                        j += 4;
                    } else {
                        piece.append(n);
                    }
                } else {
                    piece.append(ch);
                }
            }
            out.append(piece);
            from = q + 1;
        }
        return out.toString();
    }

    private static String quote(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char ch : s.toCharArray()) {
            switch (ch) {
                case '"': b.append("\\\""); break;
                case '\\': b.append("\\\\"); break;
                case '\n': b.append("\\n"); break;
                default:
                    if (ch < 0x20) {
                        b.append(String.format("\\u%04x", (int) ch));
                    } else {
                        b.append(ch);
                    }
            }
        }
        return b.append('"').toString();
    }

    private static String shorten(String s) {
        return s.length() > 300 ? s.substring(0, 300) + "..." : s;
    }
}
