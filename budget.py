import speech_recognition as sr, pyttsx3, pyaudio, numpy as np, asyncio, os, threading, subprocess, json
from datetime import datetime
from ollama import AsyncClient, Client
from nanowakeword import NanoInterpreter
from playsound3 import playsound
from duckduckgo_search import DDGS
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

DEBUG = False

SAFE_ROOT = Path(__file__).resolve().parent / "accessible"  # The folder where the AI is allowed to read/write files. It will not be able to access files outside this folder. (for security reasons)

with open(os.path.join(SAFE_ROOT, "global_prompt.txt"), "r", encoding="utf-8") as f:
    GLOBAL_PROMPT = f.read().strip()

FORMAT = pyaudio.paInt16    #
CHANNELS = 1                # AUDIO PARAMS
RATE = 16000                #  do not change these values unless you know what you are doing.
CHUNK = 1280                #

INPUT_DEVICE = 0 # If 0, it will asks at startup

COMMAND_DURATION = 10  # time in seconds to record after the wake word is detected
MAX_CONTEXT = 20       # include both user, assistant, tools and system messages in the context. So always put it more than you want it to remember.

WAKE_MODEL = "eris_v1" # name of the model in ressources/model/ folder. You can train your own model with nanowakeword and put it in this folder to get a custom wake word detector.
WAKE_SENSIBILITY = 0.95 # make the model more or less sensitive to the wake word (closer to 1 is less sensitive). 0.95 is a good compromise between false positives and false negatives.

AI_AGENT = "gemma4:e2b"
# ^^^^ SmolLM3-3B || gemma4:e2b || gemma4:e4b or even higher depending of your VRAM and the performance you want. From left to right: worst/less performance required to best/more performance required.
RECOGNITION_LANGUAGE = "fr-FR" # Change it to en-US to recognize english 

TTS_RATE = 175  # voice's speed in word/minutes

# key-words used to automatically choose a voice installed on system 
# depending on the detected language (voices usable depends on OS/config)
VOICE_KEYWORDS = {
    "fr": ["fr", "french", "france", "hortense", "julie"],
    "en": ["en", "english", "us", "gb", "zira", "david"],
}

# ============================================================

file = f"./ressources/AIs"

if not os.path.exists(file):
    with open(file, "w") as f:
        f.write("")

with open(file) as f:
    if not AI_AGENT in f.read():
        try:
            subprocess.run(["ollama", "pull", AI_AGENT], check=True)
            with open(file, "a") as fw:
                fw.write(f"{AI_AGENT}\n")

        except subprocess.CalledProcessError:
            print("Error: Couldn't download the AI agent, please make sure you downloaded ollama and try again later or with another agent.")
            exit(1)


def debug(text):
    """Affiche un message de debug avec l'heure."""
    if DEBUG:
        if isinstance(text, str):
            pre_text = ""
            while text.startswith(("\n", "\t")):
                pre_text += text[0]
                text = text[1:]

            print(f"{pre_text}[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {text}")

        else:
            print(f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {text}")


ollama_client = AsyncClient()
ollama_sync_client = Client()

recognizer = sr.Recognizer()

response_task = None
interrupt_flag = threading.Event()
speaking_finished = threading.Event()
speaking_finished.set()
audio_lock = threading.Lock()

p_audio = pyaudio.PyAudio()

tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", TTS_RATE)
_tts_lock = threading.Lock()

def _on_word(name, location, length):
    # callback appelé à chaque mot prononcé : permet de couper la voix en cours de route
    if interrupt_flag.is_set():
        tts_engine.stop()

tts_engine.connect("started-word", _on_word)

def _pick_voice(lang: str):
    keywords = VOICE_KEYWORDS.get(lang, VOICE_KEYWORDS["en"])
    for v in tts_engine.getProperty("voices"):
        haystack = f"{v.id} {v.name}".lower()
        if any(k in haystack for k in keywords):
            return v.id
    return None

def set_voice(lang: str):
    voice_id = _pick_voice(lang)
    if voice_id:
        with _tts_lock:
            tts_engine.setProperty("voice", voice_id)
    else:
        debug(f"[TTS] Aucune voix trouvée pour la langue '{lang}', voix par défaut conservée.")

def speak(text: str):
    """Fait parler le texte donné (bloquant), interruptible via interrupt_flag."""
    if not text.strip():
        return

    speaking_finished.clear()
    try:
        with _tts_lock:
            tts_engine.say(text)
            tts_engine.runAndWait()
    except Exception as e:
        debug(f"[Erreur TTS] {e}")
    finally:
        speaking_finished.set()

def web_search(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=5, region="fr-fr")

        if not results:
            return "Aucun résultats trouvé."
        return "\n\n".join(f"- {r['title']}: {r['body']}" for r in results)

    except Exception as e:
        return f"Erreur lors de la recherche: {e}"

def read_file(name: str) -> str:
    try:
        with open(os.path.join(SAFE_ROOT, name)) as f:
            return f.read()

    except FileNotFoundError:
        return f"Le fichier {name}, n'existe pas."

    except Exception as e:
        return f"Erreur lors de la lecture: {e}"

def create_file(name: str, text: str) -> str:
    path = os.path.join(SAFE_ROOT, name)

    if os.path.exists(path):
        return "Le fichier existe déjà."

    try:
        with open(path, "w") as f:
            f.write(text)

        return "Fichier écris avec succès."

    except PermissionError:
        return "Accès refusé: permission insufisante."

    except FileExistsError:
        return f"Un fichier nommé {name} existe déjà."

    except Exception as e:
        return f"Erreur lors de l'écriture: {e}"

def clear_context() -> str:
    global context
    context = []

    if len(context) > 0:
        return "Le contexte n'a pas pu être supprimé."
    return "Le contexte a bien été supprimé."

with open("./ressources/tools.json", "r") as f:
    TOOLS = json.load(f)

AVAILABLE_FUNCTIONS = {
    "web_search": web_search,
    "read_file": read_file,
    "create_file": create_file,
    "clear_context": clear_context,
}

async def ask_ai(question: str):
    global context

    added_context = False

    messages = [{"role": "system", "content": GLOBAL_PROMPT}]
    messages.extend(context)
    messages.append({"role": "user", "content": question})

    print(messages)

    try:
        # appel silencieux pour savoir si l'IA veut appeler un outil, avant de commencer à streamer la réponse
        response = await ollama_client.chat(model=AI_AGENT, messages=messages, tools=TOOLS)

        if response["message"].get("tool_calls"):
            messages.append(response["message"])

            for tool_call in response["message"]["tool_calls"]:
                fn_name = tool_call["function"]["name"]
                fn_args = tool_call["function"]["arguments"]
                fn = AVAILABLE_FUNCTIONS.get(fn_name)

                if fn:
                    debug(f"[Outil appelé] {fn_name}({fn_args})")
                    result = fn(**fn_args)
                    messages.append({"role": "tool", "content": result})

        print("\nAI > ", end="", flush=True)
        response_text = await asyncio.to_thread(_generate_and_speak, messages)
        print()

        context.append({"role": "user", "content": question})
        context.append({"role": "assistant", "content": response_text})

        added_context = True

        if len(context) > MAX_CONTEXT * 2:
            context = context[-MAX_CONTEXT * 2:]

    except asyncio.CancelledError:

        debug("\n\n[Réponse interrompue]")
        if not added_context:
            context.append({"role": "user", "content": question})
            context.append({"role": "assistant", "content": "[Réponse interrompue]"})

        raise

    except Exception as e:
        debug(f"\n\n[Erreur Ollama] {e}")

def _generate_and_speak(messages: list) -> str:
    """Récupère la réponse d'Ollama en streaming (pour l'affichage), puis la fait parler avec pyttsx3."""
    interrupt_flag.clear()
    response_text = ""

    try:
        stream = ollama_sync_client.chat(model=AI_AGENT, messages=messages, stream=True)

        for chunk in stream:
            if interrupt_flag.is_set():
                break

            content = chunk["message"]["content"]
            print(content, end="", flush=True)
            response_text += content

        if not interrupt_flag.is_set():
            speak(response_text)

    except Exception as e:
        debug(f"[Erreur _generate_and_speak] {e}")

    return response_text

async def cancel_ai_response():
    global response_task

    if response_task is not None and not response_task.done():
        debug("Annulation de la réponse IA...")
        interrupt_flag.set()
        tts_engine.stop()

        response_task.cancel()
        try:
            await response_task
        except asyncio.CancelledError:
            pass

    response_task = None

async def read_audio_chunk(stream):
    loop = asyncio.get_running_loop()

    def _read():
        with audio_lock:
            return stream.read(CHUNK, exception_on_overflow=False)

    return await loop.run_in_executor(None, _read)

def transcribe(raw_audio: bytes):
    """Transcrit l'audio brut via Google Speech Recognition (remplace Whisper). Retourne (texte, langue)."""
    audio_data = sr.AudioData(raw_audio, RATE, 2)  # 2 octets/échantillon = 16 bits
    lang_code = RECOGNITION_LANGUAGE.split("-")[0]

    try:
        text = recognizer.recognize_google(audio_data, language=RECOGNITION_LANGUAGE)
        return text, lang_code

    except sr.UnknownValueError:
        return "", lang_code

    except sr.RequestError as e:
        debug(f"[Erreur Google Speech Recognition] {e}")
        return "", lang_code

async def main():
    global response_task, context

    interpreter = NanoInterpreter.load_model(f"./ressources/model/{WAKE_MODEL}.onnx")

    input_device = INPUT_DEVICE
    if input_device == 0:
        print("\n=== Périphériques audio disponibles ===")

        for i in range(p_audio.get_device_count()):
            info = p_audio.get_device_info_by_index(i)
            print(f"[{i}] {info['name']} | Entrées: {info['maxInputChannels']} | Sorties: {info['maxOutputChannels']} | Sample rate: {info['defaultSampleRate']}")

        default_input = p_audio.get_default_input_device_info()
        print("\n=== Entrée par défaut ===")
        print(f"Index : {default_input['index']}")
        print(f"Nom   : {default_input['name']}")

        input_device = int(input("Use which Entry ?\n> "))

    stream = p_audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
        input_device_index=input_device,
    )

    context = []

    print(f"\nReady! The wake word is Eris.")

    try:
        while True:
            audio_data = await read_audio_chunk(stream)
            audio_int16 = np.frombuffer(audio_data, dtype=np.int16)

            prediction = interpreter.predict(audio_int16)
            probability = prediction[WAKE_MODEL]

            if probability > WAKE_SENSIBILITY:

                if response_task is not None and not response_task.done():
                    await cancel_ai_response()

                print("\nWake word detected!")
                playsound("./ressources/activation.mp3", False)

                command_chunks = int((RATE / CHUNK) * COMMAND_DURATION)
                frames = []

                for _ in range(command_chunks):
                    frames.append(await read_audio_chunk(stream))

                print("Processing...")

                raw_audio = b"".join(frames)

                loop = asyncio.get_running_loop()
                transcribed_text, detected_language = await loop.run_in_executor(None, transcribe, raw_audio)

                print(f"Result: {transcribed_text}")

                if transcribed_text:
                    set_voice(detected_language)
                    response_task = asyncio.create_task(ask_ai(transcribed_text))
                else:
                    debug("Aucun texte transcrit, commande ignorée.")

                interpreter.reset()
                print(f"\nReady! The wake word is Eris")

    except KeyboardInterrupt:
        print("\nStopping application")

    finally:
        await cancel_ai_response()
        stream.stop_stream()
        stream.close()
        p_audio.terminate()

if __name__ == "__main__":
    asyncio.run(main())