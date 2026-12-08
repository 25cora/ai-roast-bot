"""Generate a short line with a local Ollama server and optionally speak it."""

import sys


def roast(expression, *, speak):
    import httpx
    from ollama import Client, ResponseError

    client = Client(host="http://127.0.0.1:11434", timeout=30, trust_env=False)
    prompt = (
        f"Write one playful joke about a fictional character making a {expression.lower()} face. "
        "Use at most 20 words. Focus on the situation and avoid personal or appearance-based insults."
    )
    try:
        response = client.generate(model="llama3:8b", prompt=prompt, options={"num_predict": 64})
    except (ConnectionError, httpx.RequestError, ResponseError) as error:
        print(f"Ollama generation failed. Check that Ollama is running and llama3:8b is installed. {error}",
              file=sys.stderr)
        return

    line = response.response.strip()
    print(f"AI roast: {line}")
    if speak and line:
        import pyttsx3

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            engine.say(line)
            engine.runAndWait()
        except (RuntimeError, OSError) as error:
            print(f"Text-to-speech failed. {error}", file=sys.stderr)
