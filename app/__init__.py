import logging
from datetime import datetime
from flask import Flask, jsonify, render_template, request
from app.config import get_config
from app.extensions import csrf, limiter, talisman
from app.security import configure_security


def create_app(config_object=None) -> Flask:
    """Application factory pattern for Flask."""
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )

    if config_object is None:
        config_object = get_config()
    app.config.from_object(config_object)

    # Logging setup
    logging.basicConfig(
        level=logging.INFO if not app.config.get("DEBUG") else logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Initialize extensions
    csrf.init_app(app)
    limiter.init_app(app)
    configure_security(app, talisman)

    # Register Blueprints
    from app.routes.main import main_bp
    from app.routes.api import api_bp
    from app.routes.exports import exports_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(exports_bp)

    # Error Handlers
    @app.errorhandler(404)
    def page_not_found(e):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Endpoint not found."}), 404
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        app.logger.error(f"Internal server error: {e}")
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "An internal server error occurred."}), 500
        return render_template("errors/500.html"), 500

    # Context Processors
    @app.context_processor
    def inject_globals():
        return {
            "current_year": datetime.now().year,
            "app_name": "AI Travel Agent",
            "app_tagline": "Curated Multi-Agent Journeys",
        }

    return app
