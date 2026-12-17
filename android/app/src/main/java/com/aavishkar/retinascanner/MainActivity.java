package com.aavishkar.retinascanner;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.DownloadManager;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.URLUtil;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.Toast;

import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.util.Locale;

/**
 * Lightweight Android WebView shell around the deployed Retina Screening Streamlit Cloud app.
 * Handles gallery/photo selection and in-app HTTP or blob PDF report downloads cleanly.
 */
public class MainActivity extends AppCompatActivity {

    private static final String APP_URL = "https://retinascanner-ba6vgzuqnno9ufghd3bahe.streamlit.app/";
    private static final String APP_HOST = "retinascanner-ba6vgzuqnno9ufghd3bahe.streamlit.app";

    private WebView webView;
    private ProgressBar progressBar;
    private LinearLayout errorView;
    private ValueCallback<Uri[]> pendingFileCallback;

    private String pendingHttpDownloadUrl;
    private String pendingHttpDisposition;
    private String pendingHttpMimeType;

    private final ActivityResultLauncher<Intent> fileChooserLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.StartActivityForResult(),
                    result -> {
                        if (pendingFileCallback == null) {
                            return;
                        }
                        Uri[] uris = null;
                        if (result.getResultCode() == Activity.RESULT_OK && result.getData() != null) {
                            Intent data = result.getData();
                            if (data.getClipData() != null && data.getClipData().getItemCount() > 0) {
                                ClipData clip = data.getClipData();
                                uris = new Uri[clip.getItemCount()];
                                for (int i = 0; i < clip.getItemCount(); i++) {
                                    uris[i] = clip.getItemAt(i).getUri();
                                }
                            } else if (data.getData() != null) {
                                uris = new Uri[]{data.getData()};
                            }
                        }
                        pendingFileCallback.onReceiveValue(uris);
                        pendingFileCallback = null;
                    });

    private final ActivityResultLauncher<String> legacyStoragePermissionLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.RequestPermission(),
                    granted -> {
                        if (granted && pendingHttpDownloadUrl != null) {
                            enqueueHttpDownload(
                                    pendingHttpDownloadUrl,
                                    pendingHttpDisposition,
                                    pendingHttpMimeType);
                        } else if (!granted) {
                            Toast.makeText(
                                            this,
                                            "Storage permission is required to save PDFs.",
                                            Toast.LENGTH_SHORT)
                                    .show();
                        }
                        pendingHttpDownloadUrl = null;
                        pendingHttpDisposition = null;
                        pendingHttpMimeType = null;
                    });

    @SuppressLint({"SetJavaScriptEnabled", "JavascriptInterface"})
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        webView = findViewById(R.id.webView);
        progressBar = findViewById(R.id.progressBar);
        errorView = findViewById(R.id.errorView);
        Button retryButton = findViewById(R.id.retryButton);
        retryButton.setOnClickListener(v -> loadAppUrl());

        CookieManager cookieManager = CookieManager.getInstance();
        cookieManager.setAcceptCookie(true);
        cookieManager.setAcceptThirdPartyCookies(webView, true);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setAllowContentAccess(true);
        settings.setAllowFileAccess(true);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);

        webView.addJavascriptInterface(new PdfDownloadBridge(), "RetinaPdfBridge");

        webView.setWebViewClient(
                new WebViewClient() {
                    @Override
                    public boolean shouldOverrideUrlLoading(
                            WebView view, WebResourceRequest request) {
                        Uri uri = request.getUrl();
                        String host = uri.getHost();
                        if (host != null && isInternalHost(host)) {
                            return false;
                        }
                        try {
                            startActivity(new Intent(Intent.ACTION_VIEW, uri));
                        } catch (ActivityNotFoundException ignored) {
                        }
                        return true;
                    }

                    @Override
                    public void onPageFinished(WebView view, String url) {
                        super.onPageFinished(view, url);
                        progressBar.setVisibility(View.GONE);
                    }

                    @Override
                    public void onReceivedError(
                            WebView view, WebResourceRequest request, WebResourceError error) {
                        super.onReceivedError(view, request, error);
                        if (request.isForMainFrame()) {
                            progressBar.setVisibility(View.GONE);
                            errorView.setVisibility(View.VISIBLE);
                        }
                    }
                });

        webView.setWebChromeClient(
                new WebChromeClient() {
                    @Override
                    public void onProgressChanged(WebView view, int newProgress) {
                        if (newProgress >= 100) {
                            progressBar.setVisibility(View.GONE);
                        } else {
                            progressBar.setVisibility(View.VISIBLE);
                            progressBar.setProgress(newProgress);
                        }
                    }

                    @Override
                    public boolean onShowFileChooser(
                            WebView view,
                            ValueCallback<Uri[]> filePathCallback,
                            FileChooserParams fileChooserParams) {
                        if (pendingFileCallback != null) {
                            pendingFileCallback.onReceiveValue(null);
                            pendingFileCallback = null;
                        }
                        pendingFileCallback = filePathCallback;

                        Intent picker = new Intent(Intent.ACTION_GET_CONTENT);
                        picker.addCategory(Intent.CATEGORY_OPENABLE);
                        picker.setType("image/*");
                        picker.putExtra(
                                Intent.EXTRA_MIME_TYPES,
                                new String[]{
                                    "image/png",
                                    "image/jpeg",
                                    "image/bmp",
                                    "image/tiff"
                                });

                        try {
                            fileChooserLauncher.launch(Intent.createChooser(picker, "Select fundus photo"));
                            return true;
                        } catch (ActivityNotFoundException e) {
                            pendingFileCallback = null;
                            return false;
                        }
                    }
                });

        webView.setDownloadListener(
                (url, userAgent, contentDisposition, mimetype, contentLength) -> {
                    if (url == null) {
                        return;
                    }
                    String guessedName = guessPdfFileName(url, contentDisposition, mimetype);
                    if (url.startsWith("blob:") || url.startsWith("data:")) {
                        handleBlobOrDataDownload(url, guessedName);
                        return;
                    }
                    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q
                            && ContextCompat.checkSelfPermission(
                                            this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
                                    != PackageManager.PERMISSION_GRANTED) {
                        pendingHttpDownloadUrl = url;
                        pendingHttpDisposition = contentDisposition;
                        pendingHttpMimeType = mimetype;
                        legacyStoragePermissionLauncher.launch(
                                Manifest.permission.WRITE_EXTERNAL_STORAGE);
                        return;
                    }
                    enqueueHttpDownload(url, contentDisposition, mimetype);
                });

        getOnBackPressedDispatcher()
                .addCallback(
                        this,
                        new OnBackPressedCallback(true) {
                            @Override
                            public void handleOnBackPressed() {
                                if (webView.canGoBack()) {
                                    webView.goBack();
                                } else {
                                    setEnabled(false);
                                    getOnBackPressedDispatcher().onBackPressed();
                                }
                            }
                        });

        if (savedInstanceState != null) {
            webView.restoreState(savedInstanceState);
        } else {
            loadAppUrl();
        }
    }

    @Override
    protected void onSaveInstanceState(@NonNull Bundle outState) {
        super.onSaveInstanceState(outState);
        webView.saveState(outState);
    }

    private void loadAppUrl() {
        errorView.setVisibility(View.GONE);
        progressBar.setVisibility(View.VISIBLE);
        webView.loadUrl(APP_URL);
    }

    private static boolean isInternalHost(@NonNull String host) {
        String lower = host.toLowerCase(Locale.US);
        return lower.equals(APP_HOST)
                || lower.endsWith(".streamlit.app")
                || lower.endsWith(".streamlit.io");
    }

    private static String guessPdfFileName(
            String url, String contentDisposition, String mimetype) {
        String guessed = URLUtil.guessFileName(url, contentDisposition, mimetype);
        if (guessed == null || guessed.trim().isEmpty() || "downloadfile.bin".equals(guessed)) {
            return "retina_screening_report.pdf";
        }
        return guessed.replaceAll("[^a-zA-Z0-9._-]", "_");
    }

    private void enqueueHttpDownload(
            String url, String contentDisposition, String mimetype) {
        try {
            String filename = guessPdfFileName(url, contentDisposition, mimetype);
            DownloadManager.Request req = new DownloadManager.Request(Uri.parse(url));
            String cookies = CookieManager.getInstance().getCookie(url);
            if (cookies != null) {
                req.addRequestHeader("Cookie", cookies);
            }
            req.setMimeType(mimetype != null ? mimetype : "application/pdf");
            req.setTitle(filename);
            req.setDescription("Retina screening report");
            req.setNotificationVisibility(
                    DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
            req.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, filename);

            DownloadManager dm = (DownloadManager) getSystemService(Context.DOWNLOAD_SERVICE);
            if (dm != null) {
                dm.enqueue(req);
                Toast.makeText(this, "Downloading " + filename + "...", Toast.LENGTH_SHORT).show();
            }
        } catch (Exception e) {
            Toast.makeText(this, "Unable to download PDF.", Toast.LENGTH_SHORT).show();
        }
    }

    private void handleBlobOrDataDownload(String blobOrDataUrl, String filename) {
        String currentHost = Uri.parse(webView.getUrl() != null ? webView.getUrl() : "").getHost();
        if (currentHost == null || !isInternalHost(currentHost)) {
            return;
        }
        if (blobOrDataUrl.startsWith("data:")) {
            new PdfDownloadBridge().saveDataUrl(blobOrDataUrl, filename);
            return;
        }
        String quotedUrl = JSONObject.quote(blobOrDataUrl);
        String quotedName = JSONObject.quote(filename);
        String js =
                "(function(){"
                        + "fetch(" + quotedUrl + ").then(function(r){return r.blob();}).then(function(b){"
                        + "var fr=new FileReader();"
                        + "fr.onloadend=function(){window.RetinaPdfBridge.saveDataUrl(fr.result," + quotedName + ");};"
                        + "fr.readAsDataURL(b);"
                        + "}).catch(function(){});"
                        + "})();";
        webView.evaluateJavascript(js, null);
    }

    private final class PdfDownloadBridge {
        @JavascriptInterface
        public void saveDataUrl(String dataUrl, String rawFilename) {
            if (dataUrl == null || !dataUrl.contains("base64,")) {
                return;
            }
            String safeName =
                    (rawFilename == null || rawFilename.trim().isEmpty())
                            ? "retina_screening_report.pdf"
                            : rawFilename.replaceAll("[^a-zA-Z0-9._-]", "_");
            if (!safeName.toLowerCase(Locale.US).endsWith(".pdf")) {
                safeName = safeName + ".pdf";
            }

            try {
                String base64Part = dataUrl.substring(dataUrl.indexOf("base64,") + 7);
                byte[] bytes = Base64.decode(base64Part, Base64.DEFAULT);
                Uri savedUri = null;

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ContentValues values = new ContentValues();
                    values.put(MediaStore.Downloads.DISPLAY_NAME, safeName);
                    values.put(MediaStore.Downloads.MIME_TYPE, "application/pdf");
                    values.put(
                            MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS);
                    savedUri =
                            getContentResolver()
                                    .insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                    if (savedUri != null) {
                        try (OutputStream out = getContentResolver().openOutputStream(savedUri)) {
                            if (out != null) {
                                out.write(bytes);
                            }
                        }
                    }
                } else if (ContextCompat.checkSelfPermission(
                                MainActivity.this, Manifest.permission.WRITE_EXTERNAL_STORAGE)
                        == PackageManager.PERMISSION_GRANTED) {
                    File dir =
                            Environment.getExternalStoragePublicDirectory(
                                    Environment.DIRECTORY_DOWNLOADS);
                    if (!dir.exists()) {
                        //noinspection ResultOfMethodCallIgnored
                        dir.mkdirs();
                    }
                    File outFile = new File(dir, safeName);
                    try (FileOutputStream out = new FileOutputStream(outFile)) {
                        out.write(bytes);
                    }
                }

                final String display = safeName;
                final Uri viewUri = savedUri;
                runOnUiThread(
                        () -> {
                            Toast.makeText(
                                            MainActivity.this,
                                            "Saved to Downloads: " + display,
                                            Toast.LENGTH_LONG)
                                    .show();
                            if (viewUri != null) {
                                Intent viewIntent = new Intent(Intent.ACTION_VIEW);
                                viewIntent.setDataAndType(viewUri, "application/pdf");
                                viewIntent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                                try {
                                    startActivity(viewIntent);
                                } catch (ActivityNotFoundException ignored) {
                                }
                            }
                        });
            } catch (Exception e) {
                runOnUiThread(
                        () ->
                                Toast.makeText(
                                                MainActivity.this,
                                                "Failed to save PDF.",
                                                Toast.LENGTH_SHORT)
                                        .show());
            }
        }
    }
}
