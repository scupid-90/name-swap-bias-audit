"""One cheap test call before a paid run. Prints whether the key and model work; never prints the key.

Usage (from the project folder):  set -a; source .env; set +a; python src/check_api.py
"""
import os, sys

key = os.environ.get("ANTHROPIC_API_KEY", "")
model = os.environ.get("MODEL", "claude-sonnet-5-5")
bad_chars = any(c in key for c in "\"' ")
print(f"key present: {bool(key)} | starts with 'sk-ant-': {key.startswith('sk-ant-')} | length: {len(key)} | "
      f"has quotes/spaces: {bad_chars} | model: {model}")
if not key:
    sys.exit("No ANTHROPIC_API_KEY. Put one line in .env:  ANTHROPIC_API_KEY=sk-ant-...  (no quotes, no spaces)")
import anthropic
try:
    r = anthropic.Anthropic().messages.create(model=model, max_tokens=5, messages=[{"role": "user", "content": "Say OK"}])
    print("API OK:", "".join(b.text for b in r.content if b.type == "text"))
except Exception as e:
    print(f"API FAILED: {getattr(e, 'status_code', '')} {type(e).__name__}: {str(e)[:300]}")
    c, depth = e.__cause__ or e.__context__, 0
    while c is not None and depth < 4:   # the real reason (SSL, DNS, httpx version...) is in the cause chain
        print(f"  caused by: {type(c).__name__}: {str(c)[:300]}")
        c, depth = c.__cause__ or c.__context__, depth + 1
    import httpx, ssl
    print(f"  versions: anthropic {anthropic.__version__}, httpx {httpx.__version__}, {ssl.OPENSSL_VERSION}, python {sys.version.split()[0]}")
    try:
        import certifi
        print(f"  certifi bundle: {certifi.where()}")
    except ImportError:
        print("  certifi not installed")
    sys.exit(1)
