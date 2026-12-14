package ca.gbc.dockcheck;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.GeolocationPermissions;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;

/**
 * Thin Android client for Dock Check.
 * The model and live data stay on the Flask server; this app shows its pages full screen
 * and adds phone features: location permission, Google Maps for directions, back button,
 * and an offline screen.
 */
public class MainActivity extends Activity {

    private static final int LOCATION_REQUEST = 1;
    private static final Uri SERVER = Uri.parse(BuildConfig.SERVER_URL);

    private static final String REPLAY = SERVER.buildUpon()
            .encodedQuery("replay=1&station=7002").build().toString();

    private WebView webView;
    private Button liveButton;
    private Button replayButton;
    private String retryUrl = SERVER.toString();
    private GeolocationPermissions.Callback pendingCallback;
    private String pendingOrigin;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        LinearLayout screen = new LinearLayout(this);
        screen.setOrientation(LinearLayout.VERTICAL);
        webView = new WebView(this);
        screen.addView(webView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));

        LinearLayout navigation = new LinearLayout(this);
        navigation.setBackgroundColor(Color.WHITE);
        liveButton = addButton(navigation, "Live map", () -> webView.loadUrl(SERVER.toString()));
        replayButton = addButton(navigation, "Replay", () -> webView.loadUrl(REPLAY));
        addButton(navigation, "Refresh", () -> webView.loadUrl(retryUrl));
        screen.addView(navigation);
        setContentView(screen);
        updateNavigation(SERVER);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);     // the map and search are JavaScript
        settings.setDomStorageEnabled(true);
        settings.setGeolocationEnabled(true);

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                if (!request.isForMainFrame()) return false;
                Uri url = request.getUrl();
                if (isOurServer(url)) {
                    return false;                // our own pages stay in the app
                }
                if ("https".equalsIgnoreCase(url.getScheme())) {
                    openOutside(url);  // Directions open in Maps or the browser.
                }
                return true;
            }

            @Override
            public void doUpdateVisitedHistory(WebView view, String url, boolean reload) {
                if (url != null && isOurServer(Uri.parse(url))) updateNavigation(Uri.parse(url));
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) {
                    if (isOurServer(request.getUrl())) updateNavigation(request.getUrl());
                    showOffline();
                }
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onGeolocationPermissionsShowPrompt(String origin, GeolocationPermissions.Callback callback) {
                if (origin == null || !isOurServer(Uri.parse(origin))) {
                    callback.invoke(origin, false, false);
                    return;
                }
                if (hasLocationPermission()) {
                    callback.invoke(origin, true, false);
                    return;
                }
                pendingOrigin = origin;
                pendingCallback = callback;
                requestPermissions(new String[]{
                        Manifest.permission.ACCESS_FINE_LOCATION,
                        Manifest.permission.ACCESS_COARSE_LOCATION}, LOCATION_REQUEST);
            }
        });

        if (savedInstanceState == null || webView.restoreState(savedInstanceState) == null) {
            webView.loadUrl(SERVER.toString());
        }
    }

    private Button addButton(LinearLayout bar, String text, Runnable action) {
        Button button = new Button(this, null, android.R.attr.borderlessButtonStyle);
        button.setText(text);
        button.setTextSize(15);
        button.setAllCaps(false);
        button.setTextColor(Color.rgb(28, 47, 62));
        button.setOnClickListener(view -> action.run());
        bar.addView(button, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        return button;
    }

    private void updateNavigation(Uri url) {
        retryUrl = url.toString();
        boolean replay = "1".equals(url.getQueryParameter("replay"));
        int active = Color.rgb(215, 244, 236);
        liveButton.setSelected(!replay);
        replayButton.setSelected(replay);
        liveButton.setBackgroundColor(replay ? Color.WHITE : active);
        replayButton.setBackgroundColor(replay ? active : Color.WHITE);
    }

    private boolean isOurServer(Uri url) {
        return SERVER.getScheme().equalsIgnoreCase(url.getScheme())
                && SERVER.getHost() != null
                && SERVER.getHost().equalsIgnoreCase(url.getHost())
                && SERVER.getPort() == url.getPort();
    }

    private void openOutside(Uri url) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, url));
        } catch (ActivityNotFoundException ignored) {
            // No app can open this link; stay on the current page.
        }
    }

    private boolean hasLocationPermission() {
        return checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                || checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == LOCATION_REQUEST && pendingCallback != null) {
            pendingCallback.invoke(pendingOrigin, hasLocationPermission(), false);
            pendingCallback = null;
            pendingOrigin = null;
        }
    }

    private void showOffline() {
        String html = "<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
                + "<style>body{font-family:sans-serif;display:flex;flex-direction:column;align-items:center;"
                + "justify-content:center;height:90vh;margin:0 24px;text-align:center;color:#222}"
                + "</style></head><body>"
                + "<h2>Can't reach Dock Check</h2>"
                + "<p>Check your connection and tap Refresh to try again.</p></body></html>";
        webView.loadDataWithBaseURL(retryUrl, html, "text/html", "utf-8", retryUrl);
    }

    @Override
    public void onBackPressed() {
        String current = webView.getUrl();
        if (current != null && isOurServer(Uri.parse(current))
                && Uri.parse(current).getQueryParameter("station") != null) {
            // The web app selects stations with replaceState, so goBack alone skips search.
            webView.evaluateJavascript(
                    "(function(){var b=document.getElementById('back');"
                    + "if(!b||!b.offsetWidth)return false;b.click();return true;})()",
                    handled -> {
                        if (!"true".equals(handled)) goBackOrExit();
                    });
        } else {
            goBackOrExit();
        }
    }

    private void goBackOrExit() {
        if (webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        webView.saveState(outState);
    }

    @Override
    protected void onDestroy() {
        webView.destroy();
        super.onDestroy();
    }
}
