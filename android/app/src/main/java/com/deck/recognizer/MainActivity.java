package com.deck.recognizer;

import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AlertDialog;

import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.FileProvider;

import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int PICK_IMAGE = 1001;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView status;
    private TextView diag;
    private TextView results;
    private TextView aiStatus;
    private ProgressBar spinner;
    private Button shareButton;
    private SharedPreferences prefs;
    private File lastYdk;
    private String lastYdkText = "";
    private EditText deckName;
    private File namesFile;
    private boolean pythonReady = false;
    private boolean packReady = false;
    private LinearLayout altBox;
    private File lastShot;
    private final java.util.List<String> aiExtra = new java.util.ArrayList<>();
    private final java.util.List<String> aiSide = new java.util.ArrayList<>();
    private JSONArray lastCards = new JSONArray();
    private final Map<Integer, String> accepted = new HashMap<>();
    private Map<String, String> cardNames;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        status = findViewById(R.id.status);
        diag = findViewById(R.id.diag);
        results = findViewById(R.id.results);
        aiStatus = findViewById(R.id.ai);
        altBox = findViewById(R.id.alts);
        spinner = findViewById(R.id.spinner);
        shareButton = findViewById(R.id.share);
        Button pick = findViewById(R.id.pick);
        Button settings = findViewById(R.id.settings);
        deckName = findViewById(R.id.deckname);
        prefs = getSharedPreferences("deck", MODE_PRIVATE);

        settings.setOnClickListener(v -> showSettings());

        pick.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("image/*");
            startActivityForResult(i, PICK_IMAGE);
        });

        shareButton.setOnClickListener(v -> shareDeck());
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_IMAGE || resultCode != RESULT_OK || data == null || data.getData() == null) {
            return;
        }
        final Uri uri = data.getData();
        setBusy(true, getString(R.string.working));
        worker.execute(() -> {
            try {
                File shot = new File(getCacheDir(), "screenshot.jpg");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     OutputStream out = new FileOutputStream(shot)) {
                    byte[] buf = new byte[1 << 16];
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        out.write(buf, 0, n);
                    }
                }
                String modeKey = prefs.getString("api_key", "");
                if (prefs.getBoolean("ai_always", false) && !modeKey.isEmpty()) {
                    ensurePython();
                    ui.post(() -> setBusy(true, getString(R.string.ai_working)));
                    runAi(Python.getInstance().getModule("bridge"), shot, modeKey,
                            prefs.getString("model", "gemini-3-flash-preview"));
                    return;
                }
                ensurePython();
                File cards = ensurePack();
                PyObject bridge = Python.getInstance().getModule("bridge");
                File cache = new File(getFilesDir(), "index_cache");
                cache.mkdirs();
                File prebuilt = ensurePrebuilt();
                String json = bridge.callAttr("run", shot.getAbsolutePath(),
                        cards.getAbsolutePath(), cache.getAbsolutePath(),
                        prebuilt.getAbsolutePath()).toString();
                lastShot = shot;
                showResult(json);

                // AI escalation: only when the offline matcher left cells it is unsure about
                String key = prefs.getString("api_key", "");
                String model = prefs.getString("model", "gemini-3-flash-preview");
                int uncertain = 0;
                try {
                    uncertain = new JSONObject(json).optInt("uncertain", 0);
                } catch (Exception ignored) {
                }
                if (!key.isEmpty() && uncertain > 0) {
                    runAi(bridge, shot, key, model);
                } else if (uncertain > 0) {
                    final int left = uncertain;
                    ui.post(() -> aiStatus.setText("فيه " + left + " كارت مش واضح. ضيف مفتاح Gemini من الإعدادات وهيعرفهم."));
                }
            } catch (Throwable t) {
                showError(t.toString());
            }
        });
    }

    private void runAi(PyObject bridge, File shot, String key, String model) {
        ui.post(() -> {
            setBusy(true, getString(R.string.ai_working));
            aiStatus.setText("");
        });
        try {
            byte[] bytes = new byte[(int) shot.length()];
            try (InputStream in = new java.io.FileInputStream(shot)) {
                int off = 0;
                while (off < bytes.length) {
                    int n = in.read(bytes, off, bytes.length - off);
                    if (n < 0) {
                        break;
                    }
                    off += n;
                }
            }
            String answer = Gemini.ask(key, model, bytes, (attempt, used) -> ui.post(() ->
                    aiStatus.setText("الخدمة مشغولة دلوقتي، بنحاول تاني... (" + attempt + ")")));
            File names = ensureNames();
            if (lastCards != null && lastCards.length() > 0) {
                String m = bridge.callAttr("merge_ai", lastCards.toString(), answer, names.getAbsolutePath()).toString();
                JSONObject mo = new JSONObject(m);
                JSONObject res = mo.optJSONObject("resolved");
                final int got = res == null ? 0 : res.length();
                final int ex = mo.optJSONArray("extra") == null ? 0 : mo.optJSONArray("extra").length();
                final int sd = mo.optJSONArray("side") == null ? 0 : mo.optJSONArray("side").length();
                final int unres = mo.optJSONArray("unresolved") == null ? 0 : mo.optJSONArray("unresolved").length();
                final int left = mo.optInt("uncertain_left", 0);
                final boolean trusted = mo.optBoolean("trusted", false);
                final String diagLine = String.format("AI: متطابق %d من %d · مرتب %s",
                        mo.optInt("agree"), mo.optInt("checked"), mo.optBoolean("aligned") ? "ايوه" : "لا");
                ui.post(() -> {
                    try {
                        aiExtra.clear();
                        aiSide.clear();
                        JSONArray ea = mo.optJSONArray("extra");
                        JSONArray sa = mo.optJSONArray("side");
                        for (int q = 0; ea != null && q < ea.length(); q++) {
                            aiExtra.add(ea.getString(q));
                        }
                        for (int q = 0; sa != null && q < sa.length(); q++) {
                            aiSide.add(sa.getString(q));
                        }
                        if (res != null) {
                            java.util.Iterator<String> it = res.keys();
                            while (it.hasNext()) {
                                String k = it.next();
                                accepted.put(Integer.parseInt(k), res.getString(k));
                            }
                        }
                    } catch (Exception ignored) {
                    }
                    lastYdkText = buildYdk();
                    buildAlts();
                    setBusy(false, "");
                    String line = String.format("AI: حلّ %d كارت غامض · إكسترا %d · سايد %d", got, ex, sd);
                    if (left > 0) {
                        line += " · لسه " + left + " غامض (شوف البدائل)";
                    }
                    if (unres > 0) {
                        line += " · " + unres + " اسم مش معروف";
                    }
                    if (!trusted) {
                        line += " · ترتيب الـ AI مش مطابق، ما غيّرتش في الغامض";
                    }
                    aiStatus.setText(line);
                    if (diag != null) {
                        diag.setText(diag.getText() + "\n" + diagLine);
                    }
                    shareButton.setEnabled(true);
                });
                return;
            }
            String merged = bridge.callAttr("apply_ai_deck", answer, names.getAbsolutePath()).toString();
            JSONObject o = new JSONObject(merged);
            if (!o.optBoolean("ok", false)) {
                throw new Exception(o.optString("error", "AI failed"));
            }
            lastYdkText = o.optString("ydk");
            ui.post(() -> {
                accepted.clear();
                altBox.removeAllViews();
            });
            JSONObject counts = o.optJSONObject("counts");
            int unresolved = o.optJSONArray("unresolved") == null ? 0 : o.optJSONArray("unresolved").length();
            String line = String.format("AI: أساسي %d، إكسترا %d، سايد %d",
                    counts == null ? 0 : counts.optInt("main"),
                    counts == null ? 0 : counts.optInt("fusion"),
                    counts == null ? 0 : counts.optInt("side"));
            if (unresolved > 0) {
                line += "   (" + unresolved + " كارت لسه مش معروف)";
            }
            final String shown = line;
            ui.post(() -> {
                setBusy(false, "");
                aiStatus.setText(shown);
                shareButton.setEnabled(true);
            });
        } catch (Throwable t) {
            final String raw = String.valueOf(t.getMessage());
            ui.post(() -> {
                setBusy(false, "");
                aiStatus.setText("الذكاء الاصطناعي مش قادر يرد دلوقتي. جرّب تاني بعد شوية، أو استخدم النتيجة العادية.");
                if (diag != null) {
                    diag.setText(diag.getText() + "\nAI: " + raw);
                }
            });
        }
    }

    private File ensurePrebuilt() throws Exception {
        File out = new File(getFilesDir(), "index_v7.npz");
        if (out.exists() && out.length() > 1000) {
            return out;
        }
        File tmp = new File(getFilesDir(), "index_v7.tmp");
        try (InputStream in = getAssets().open("index.npz");
             OutputStream os = new FileOutputStream(tmp)) {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) {
                os.write(buf, 0, n);
            }
        }
        tmp.renameTo(out);
        return out;
    }

    private File ensureNames() throws Exception {
        if (namesFile != null && namesFile.exists()) {
            return namesFile;
        }
        File out = new File(getFilesDir(), "names.json");
        try (InputStream in = getAssets().open("names.json");
             OutputStream os = new FileOutputStream(out)) {
            byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) > 0) {
                os.write(buf, 0, n);
            }
        }
        namesFile = out;
        return out;
    }

    private void showSettings() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(32, 16, 32, 0);

        final EditText key = new EditText(this);
        key.setHint("Gemini API key");
        key.setText(prefs.getString("api_key", ""));
        box.addView(key);

        final String[] models = {"gemini-3-flash-preview", "gemini-3.8-flash"};
        final String[] labels = {"Flash (أرخص وأسرع)", "Flash الجديد (أقوى، أغلى شوية)"};
        final android.widget.Spinner picker = new android.widget.Spinner(this);
        android.widget.ArrayAdapter<String> adapter = new android.widget.ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item, labels);
        picker.setAdapter(adapter);
        String saved = prefs.getString("model", models[0]);
        for (int i = 0; i < models.length; i++) {
            if (models[i].equals(saved)) {
                picker.setSelection(i);
            }
        }
        TextView modelLabel = new TextView(this);
        modelLabel.setText("النموذج");
        box.addView(modelLabel);
        box.addView(picker);

        final android.widget.CheckBox always = new android.widget.CheckBox(this);
        always.setText("استخدم AI دايمًا (أسرع، بيبعت الصورة كاملة)");
        always.setChecked(prefs.getBoolean("ai_always", false));
        box.addView(always);

        new AlertDialog.Builder(this)
                .setTitle(getString(R.string.settings))
                .setMessage("المفتاح بيتخزن على تليفونك بس. في وضع الترقية، الكروت الغامضة بس هي اللي بتتبعت للـ AI.")
                .setView(box)
                .setPositiveButton("حفظ", (d, w) -> {
                    prefs.edit().putString("api_key", key.getText().toString().trim())
                            .putString("model", models[picker.getSelectedItemPosition()])
                            .putBoolean("ai_always", always.isChecked())
                            .apply();
                    Toast.makeText(this, "اتحفظ", Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton("إلغاء", null)
                .show();
    }

    private void ensurePython() {
        if (!pythonReady) {
            if (!Python.isStarted()) {
                Python.start(new AndroidPlatform(this));
            }
            pythonReady = true;
        }
    }

    /** Copy the bundled card pack out of assets once, so Pillow can open the files. */
    private File ensurePack() throws Exception {
        File dir = new File(getFilesDir(), "cards");
        if (packReady && dir.isDirectory() && dir.list() != null && dir.list().length > 100) {
            return dir;
        }
        ui.post(() -> status.setText(getString(R.string.preparing)));
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new Exception("cannot create " + dir);
        }
        String[] names = getAssets().list("cards");
        if (names == null) {
            throw new Exception("card pack missing from the APK");
        }
        for (String name : names) {
            File out = new File(dir, name);
            if (out.exists()) {
                continue;
            }
            try (InputStream in = getAssets().open("cards/" + name);
                 OutputStream os = new FileOutputStream(out)) {
                byte[] buf = new byte[1 << 16];
                int n;
                while ((n = in.read(buf)) > 0) {
                    os.write(buf, 0, n);
                }
            }
        }
        packReady = true;
        return dir;
    }

    private void showResult(String json) {
        ui.post(() -> {
            setBusy(false, "");
            try {
                JSONObject o = new JSONObject(json);
                if (!o.optBoolean("ok", false)) {
                    status.setText("خطأ: " + o.optString("error"));
                    results.setText(o.optString("trace", ""));
                    shareButton.setEnabled(false);
                    return;
                }
                int conf = o.optInt("confident");
                int unc = o.optInt("uncertain");
                int total = conf + unc;
                status.setText(String.format("الكروت: %d   متأكد: %d   محتاج مراجعة: %d", total, conf, unc));
                if (diag != null) {
                    JSONArray cell = o.optJSONArray("cell");
                    JSONArray img = o.optJSONArray("image");
                    String ver = "";
                    try {
                        ver = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
                    } catch (Exception ignored) {
                    }
                    diag.setText(String.format(
                            "تشخيص: نسخة %s · صورة %sx%s · مقاس الكارت %sx%s · خانات %d · متأكد %d · مراجعة %d · صور مرجعية %d · %.1f ث",
                            ver,
                            img == null ? "?" : img.optInt(0) + "", img == null ? "?" : img.optInt(1) + "",
                            cell == null ? "?" : cell.optInt(0) + "", cell == null ? "?" : cell.optInt(1) + "",
                            o.optInt("cells"), conf, unc, o.optInt("index_size"), o.optDouble("seconds", 0.0)));
                }

                StringBuilder sb = new StringBuilder();
                JSONArray cards = o.optJSONArray("cards");
                String zone = "";
                for (int i = 0; cards != null && i < cards.length(); i++) {
                    JSONObject c = cards.getJSONObject(i);
                    if (!c.optString("zone").equals(zone)) {
                        zone = c.optString("zone");
                        sb.append(zone.equals("fusion") ? "\n== الفيوجن ==\n" : (zone.equals("side") ? "\n== السايد ==\n" : "\n"));
                    }
                    String mark = c.optString("status").equals("ok") ? "✔" : "?";
                    sb.append(String.format("%s صف %d، عمود %d   %s  %s  %.2f%n",
                            mark, c.optInt("row") + 1, c.optInt("col") + 1,
                            c.optString("pwd"), c.optString("lang"), c.optDouble("score")));
                }
                results.setText(sb.toString());

                lastYdkText = o.optString("ydk");
                lastCards = cards == null ? new JSONArray() : cards;
                accepted.clear();
                aiExtra.clear();
                aiSide.clear();
                buildAlts();
                shareButton.setEnabled(true);
            } catch (Exception e) {
                status.setText("خطأ في القراءة: " + e);
            }
        });
    }

    private String nameOf(String pwd) {
        if (cardNames == null) {
            cardNames = new HashMap<>();
            try (InputStream in = getAssets().open("names.json")) {
                java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
                byte[] buf = new byte[1 << 14];
                int n;
                while ((n = in.read(buf)) > 0) {
                    bo.write(buf, 0, n);
                }
                JSONObject all = new JSONObject(bo.toString("UTF-8"));
                java.util.Iterator<String> it = all.keys();
                while (it.hasNext()) {
                    String k = it.next();
                    JSONObject e = all.optJSONObject(k);
                    if (e == null) {
                        continue;
                    }
                    java.util.Iterator<String> ek = e.keys();
                    if (ek.hasNext()) {
                        cardNames.put(k, e.optString(ek.next()));
                    }
                }
            } catch (Exception ignored) {
            }
        }
        String n = cardNames.get(pwd);
        return n == null || n.isEmpty() ? pwd : n + "  (" + pwd + ")";
    }

    /** The share file: confident cards, plus every uncertain slot the user accepted a suggestion for. */
    private String buildYdk() {
        StringBuilder main = new StringBuilder();
        StringBuilder extra = new StringBuilder();
        StringBuilder side = new StringBuilder();
        for (int i = 0; i < lastCards.length(); i++) {
            JSONObject c = lastCards.optJSONObject(i);
            if (c == null) {
                continue;
            }
            String pwd = null;
            if (c.optString("status").equals("ok")) {
                pwd = c.optString("pwd");
            } else if (accepted.containsKey(i)) {
                pwd = accepted.get(i);
            }
            if (pwd == null || pwd.isEmpty()) {
                continue;
            }
            String zone = c.optString("zone");
            (zone.equals("fusion") ? extra : (zone.equals("side") ? side : main)).append(pwd).append('\n');
        }
        if (extra.length() == 0) {
            for (String p : aiExtra) {
                extra.append(p).append('\n');
            }
        }
        if (side.length() == 0) {
            for (String p : aiSide) {
                side.append(p).append('\n');
            }
        }
        return "#created by Deck\n#main\n" + main + "#extra\n" + extra + "!side\n" + side;
    }

    private android.graphics.Bitmap cropOf(JSONObject c) {
        try {
            if (lastShot == null || !lastShot.exists()) {
                return null;
            }
            android.graphics.Bitmap full = android.graphics.BitmapFactory.decodeFile(lastShot.getAbsolutePath());
            if (full == null) {
                return null;
            }
            int x = Math.max(0, c.optInt("x"));
            int y = Math.max(0, c.optInt("y"));
            int w = Math.min(c.optInt("w"), full.getWidth() - x);
            int h = Math.min(c.optInt("h"), full.getHeight() - y);
            if (w <= 0 || h <= 0) {
                return null;
            }
            return android.graphics.Bitmap.createBitmap(full, x, y, w, h);
        } catch (Throwable t) {
            return null;
        }
    }

    private android.graphics.Bitmap faceOf(String file) {
        try {
            return android.graphics.BitmapFactory.decodeFile(new File(new File(getFilesDir(), "cards"), file).getAbsolutePath());
        } catch (Throwable t) {
            return null;
        }
    }

    private View column(android.graphics.Bitmap bmp, String caption, int dpW, int dpH) {
        float d = getResources().getDisplayMetrics().density;
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding((int) (4 * d), (int) (4 * d), (int) (4 * d), (int) (4 * d));
        android.widget.ImageView iv = new android.widget.ImageView(this);
        iv.setLayoutParams(new LinearLayout.LayoutParams((int) (dpW * d), (int) (dpH * d)));
        iv.setScaleType(android.widget.ImageView.ScaleType.FIT_CENTER);
        if (bmp != null) {
            iv.setImageBitmap(bmp);
        }
        col.addView(iv);
        TextView t = new TextView(this);
        t.setText(caption);
        t.setTextColor(0xFFC9D0EA);
        t.setTextSize(10);
        t.setLayoutParams(new LinearLayout.LayoutParams((int) (dpW * d), LinearLayout.LayoutParams.WRAP_CONTENT));
        col.addView(t);
        return col;
    }

    private void buildAlts() {
        altBox.removeAllViews();
        boolean any = false;
        for (int i = 0; i < lastCards.length(); i++) {
            final JSONObject c = lastCards.optJSONObject(i);
            if (c == null || c.optString("status").equals("ok")) {
                continue;
            }
            final JSONArray cands = c.optJSONArray("cands");
            if (cands == null || cands.length() == 0) {
                continue;
            }
            if (!any) {
                any = true;
                TextView head = new TextView(this);
                head.setText("\nبدائل للكروت الغامضة: الأولى صورتك، وبعدها أقرب الكروت. اضغط على الصح عشان يدخل الديك");
                head.setTextColor(0xFFF5B300);
                head.setTextSize(14);
                altBox.addView(head);
            }
            final int idx = i;
            TextView label = new TextView(this);
            label.setText(String.format("صف %d، عمود %d", c.optInt("row") + 1, c.optInt("col") + 1));
            label.setTextColor(0xFFE6E9F5);
            label.setTextSize(13);
            label.setPadding(0, 14, 0, 0);
            altBox.addView(label);
            android.widget.HorizontalScrollView hs = new android.widget.HorizontalScrollView(this);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setLayoutDirection(View.LAYOUT_DIRECTION_LTR);
            hs.addView(row);
            row.addView(column(cropOf(c), "صورتك", 64, 92));
            final java.util.List<View> cols = new java.util.ArrayList<>();
            for (int k = 0; k < cands.length(); k++) {
                final JSONObject cd = cands.optJSONObject(k);
                final String pwd = cd.optString("pwd");
                String nm = nameOf(pwd);
                if (nm.length() > 34) {
                    nm = nm.substring(0, 34);
                }
                final View col = column(faceOf(cd.optString("file")),
                        String.format("%s\n%.2f", nm, cd.optDouble("score")), 64, 92);
                cols.add(col);
                if (pwd.equals(accepted.get(idx))) {
                    col.setBackgroundColor(0xFF2E7D32);
                }
                col.setOnClickListener(v -> {
                    if (pwd.equals(accepted.get(idx))) {
                        accepted.remove(idx);
                    } else {
                        accepted.put(idx, pwd);
                    }
                    for (int j = 0; j < cols.size(); j++) {
                        boolean on = cands.optJSONObject(j).optString("pwd").equals(accepted.get(idx));
                        cols.get(j).setBackgroundColor(on ? 0xFF2E7D32 : 0x00000000);
                    }
                    lastYdkText = buildYdk();
                });
                row.addView(col);
            }
            altBox.addView(hs);
        }
    }

    private void showError(String message) {
        ui.post(() -> {
            setBusy(false, "");
            status.setText("خطأ: " + message);
            Toast.makeText(this, "مش قادر أقرأ الصورة", Toast.LENGTH_LONG).show();
        });
    }

    private static String safeName(String raw) {
        String name = (raw == null ? "" : raw).trim();
        name = name.replaceAll("[\\\\/:*?\"<>|\\n\\r\\t]", "_");
        if (name.isEmpty()) {
            name = "deck";
        }
        return name.length() > 60 ? name.substring(0, 60) : name;
    }

    private void shareDeck() {
        if (lastYdkText == null || lastYdkText.isEmpty()) {
            return;
        }
        String name = safeName(deckName == null ? "" : deckName.getText().toString());
        try {
            File ydk = new File(getCacheDir(), name + ".ydk");
            String body = "#deck: " + name + "\n" + lastYdkText;
            try (FileOutputStream out = new FileOutputStream(ydk)) {
                out.write(body.getBytes("UTF-8"));
            }
            lastYdk = ydk;
        } catch (Exception e) {
            status.setText("خطأ في الحفظ: " + e);
            return;
        }
        Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", lastYdk);
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("application/octet-stream");
        send.putExtra(Intent.EXTRA_STREAM, uri);
        send.putExtra(Intent.EXTRA_SUBJECT, lastYdk.getName());
        send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivity(Intent.createChooser(send, getString(R.string.share)));
    }

    private void setBusy(boolean busy, String message) {
        spinner.setVisibility(busy ? View.VISIBLE : View.GONE);
        if (!message.isEmpty()) {
            status.setText(message);
        }
    }
}
