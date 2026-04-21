import httpx
import asyncio
import json

async def diagnose():
    base_url = "http://127.0.0.1:11434"
    print(f"Diagnosing Ollama at {base_url}...")
    async with httpx.AsyncClient() as client:
        # 1. Tags
        try:
            resp = await client.get(f"{base_url}/api/tags")
            print(f"GET /api/tags -> Status: {resp.status_code}")
            if resp.status_code == 200:
                models = [m['name'] for m in resp.json().get('models', [])]
                print(f"Available Models: {models}")
        except Exception as e:
            print(f"Error checking models: {e}")

        # 2. Test Generate with a tiny prompt
        try:
            payload = {"model": "llama3", "prompt": "hi", "stream": False}
            print(f"Testing /api/generate with llama3...")
            resp = await client.post(f"{base_url}/api/generate", json=payload, timeout=10.0)
            print(f"POST /api/generate -> Status: {resp.status_code}")
            if resp.status_code == 200:
                print(f"Response: {resp.json().get('response')}")
            else:
                print(f"Error Body: {resp.text}")
        except Exception as e:
            print(f"POST /api/generate failed: {e}")

if __name__ == "__main__":
    asyncio.run(diagnose())
