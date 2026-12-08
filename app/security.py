from flask import Flask, jsonify, render_template, request
from flask_talisman import Talisman

# Content Security Policy configured for Warm Sunset design system + Google Fonts & CDNs
CSP_POLICY = {
    "default-src": "'self'",
    "script-src": [
        "'self'",
        "'unsafe-inline'",  # Needed for small UI bootstrap/event scripts
        "https://cdn.jsdelivr.net",
    ],
    "style-src": [
        "'self'",
        "'unsafe-inline'",
        "https://fonts.googleapis.com",
        "https://cdn.jsdelivr.net",
    ],
    "font-src": [
        "'self'",
        "https://fonts.gstatic.com",
        "https://cdn.jsdelivr.net",
        "data:",
    ],
    "img-src": [
        "'self'",
        "data:",
        "https://images.unsplash.com",
        "https://*.openstreetmap.org",
    ],
    "connect-src": [
        "'self'",
        "https://nominatim.openstreetmap.org",
        "https://router.project-osrm.org",
    ],
}


def configure_security(app: Flask, talisman: Talisman):
    """Initialize security headers with Talisman and custom error handlers."""
    is_prod = not app.config.get("DEBUG", False)

    talisman.init_app(
        app,
        content_security_policy=CSP_POLICY,
        content_security_policy_nonce_in=[],
        force_https=is_prod,
        session_cookie_secure=is_prod,
        strict_transport_security=is_prod,
        referrer_policy="strict-origin-when-cross-origin",
    )

    @app.errorhandler(429)
    def ratelimit_handler(e):
        if request.is_json or request.path.startswith("/api/"):
            return jsonify({
                "success": False,
                "error": "Rate limit exceeded. Please wait a moment before sending another request.",
            }), 429
        return render_template("errors/429.html"), 429
