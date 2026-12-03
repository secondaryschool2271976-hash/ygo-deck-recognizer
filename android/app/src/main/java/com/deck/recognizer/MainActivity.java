package com.deck.recognizer;

import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.Button;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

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
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int PICK_IMAGE = 1001;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView status;
    private TextView results;
    private ProgressBar spinner;
    private Button shareButton;
    private File lastYdk;
    private boolean pythonReady = false;
    private boolean packReady = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        status = findViewById(R.id.status);
        results = findViewById(R.id.results);
        spinner = findViewById(R.id.spinner);
        shareButton = findViewById(R.id.share);
        Button pick = findViewById(R.id.pick);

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
                ensurePython();
                File cards = ensurePack();
                PyObject bridge = Python.getInstance().getModule("bridge");
                String json = bridge.callAttr("run", shot.getAbsolutePath(), cards.getAbsolutePath()).toString();
                showResult(json);
            } catch (Throwable t) {
                showError(t.toString());
            }
        });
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

                File ydk = new File(getCacheDir(), "deck.ydk");
                try (FileOutputStream out = new FileOutputStream(ydk)) {
                    out.write(o.optString("ydk").getBytes("UTF-8"));
                }
                lastYdk = ydk;
                shareButton.setEnabled(true);
            } catch (Exception e) {
                status.setText("خطأ في القراءة: " + e);
            }
        });
    }

    private void showError(String message) {
        ui.post(() -> {
            setBusy(false, "");
            status.setText("خطأ: " + message);
            Toast.makeText(this, "مش قادر أقرأ الصورة", Toast.LENGTH_LONG).show();
        });
    }

    private void shareDeck() {
        if (lastYdk == null || !lastYdk.exists()) {
            return;
        }
        Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", lastYdk);
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("application/octet-stream");
        send.putExtra(Intent.EXTRA_STREAM, uri);
        send.putExtra(Intent.EXTRA_SUBJECT, "deck.ydk");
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
