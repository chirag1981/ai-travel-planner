import os
from dotenv import load_dotenv
from app import create_app

load_dotenv()

app = create_app()

if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = app.config.get("DEBUG", True)

    print(f"\n=======================================================")
    print(f"  AI Travel Agent (Flask Application) Starting...")
    print(f"  URL: http://{host}:{port}")
    print(f"  Debug Mode: {debug}")
    print(f"=======================================================\n")

    app.run(host=host, port=port, debug=debug)
