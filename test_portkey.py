"""
Portkey smoke test — verifies that the Portkey API key + virtual key combo
can reach Anthropic. No finance-agent, no Tavily, no SEC dependencies.

Setup (one time):
    pip install anthropic

Run:
    export PORTKEY_API_KEY="<your portkey api key>"
    export PORTKEY_VIRTUAL_KEY="anthropic-eai"   # the slug from your Model Catalog
    python test_portkey.py

Optional overrides:
    MODEL=claude-sonnet-4-5-20250929   # default
    PORTKEY_BASE_URL=https://api.portkey.ai/v1   # default

Expected output on success:
    HTTP 200, a short greeting, and token usage stats.

If you see HTTP 401 -> bad PORTKEY_API_KEY
If you see HTTP 400 about virtual key -> wrong PORTKEY_VIRTUAL_KEY slug
If you see a connection error -> network / firewall issue
"""

import os
import sys

try:
    from anthropic import Anthropic
except ImportError:
    print("ERROR: anthropic SDK not installed. Run: pip install anthropic")
    sys.exit(1)


def main() -> int:
    portkey_api_key = os.environ.get("PORTKEY_API_KEY")
    if not portkey_api_key:
        print("ERROR: set PORTKEY_API_KEY")
        return 1

    virtual_key = os.environ.get("PORTKEY_VIRTUAL_KEY", "anthropic-eai")
    base_url = os.environ.get("PORTKEY_BASE_URL", "https://api.portkey.ai/v1")
    model = os.environ.get("MODEL", "claude-sonnet-4-5-20250929")

    print(f"base_url:       {base_url}")
    print(f"virtual_key:    {virtual_key}")
    print(f"model:          {model}")
    print(f"portkey_key:    {portkey_api_key[:3]}...{portkey_api_key[-3:]}")
    print()

    # The Anthropic SDK requires SOME api_key value. When routing through
    # Portkey with a virtual key, Portkey supplies the real upstream credential
    # server-side, so this value is unused — but the SDK rejects empty strings.
    client = Anthropic(
        api_key="placeholder-not-used-by-portkey",
        base_url=base_url,
        default_headers={
            "x-portkey-api-key": portkey_api_key,
            "x-portkey-virtual-key": virtual_key,
        },
    )

    print("Sending test message...")
    try:
        response = client.messages.create(
            model=model,
            max_tokens=100,
            messages=[
                {"role": "user", "content": "Reply with exactly: 'Portkey routing works.'"}
            ],
        )
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")
        return 1

    text = response.content[0].text if response.content else "<no content>"
    print(f"\nResponse text:  {text}")
    print(f"Stop reason:    {response.stop_reason}")
    print(f"Input tokens:   {response.usage.input_tokens}")
    print(f"Output tokens:  {response.usage.output_tokens}")
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
