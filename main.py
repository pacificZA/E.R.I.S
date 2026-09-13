import whisper, pyaudio, numpy as np, asyncio, os, threading, faulthandler, subprocess, json
from datetime import datetime
from ollama import AsyncClient, Client
from nanowakeword import NanoInterpreter
from playsound3 import playsound
from duckduckgo_search import DDGS
from pathlib import Path
from RealtimeTTS import TextToAudioStream, PiperEngine, PiperVoice

# ============================================================
# CONFIG
# ============================================================

DEBUG = True

SAFE_ROOT = Path(__name__).resolve().parent / "accessible" # The folder where the AI is allowed to read/write files. It will not be able to access files outside this folder. (for security reasons)

with open(os.path.join(SAFE_ROOT, "global_prompt.txt"), "r", encoding="utf-8") as f:
    GLOBAL_PROMPT = f.read().strip() # Either change the content of this file or change the path to another text file to change the AI's personality and behavior.

FORMAT = pyaudio.paInt16    #
CHANNELS = 1                # AUDIO PARAMS
RATE = 16000                # do not change these values unless you know what you are doing.
CHUNK = 1280                #

INPUT_DEVICE = 2 # If 0, it will asks at startup

COMMAND_DURATION = 10 # time in seconds to record after the wake word is detected
MAX_CONTEXT = 20 # include both user, assistant, tools and system messages in the context. So always put it more than you want it to remember.

WAKE_MODEL = "eris_v1" # name of the model in ressources/model/ folder. You can train your own model with nanowakeword and put it in this folder to get a custom wake word detector.
WAKE_SENSIBILITY = 0.95 # make the model more or less sensitive to the wake word (closer to 1 is less sensitive). 0.95 is a good compromise between false positives and false negatives.

AI_AGENT = "gemma4:e2b" 
# ^^^^ SmolLM3-3B || gemma4:e2b || gemma4:e4b or even higher depending of your VRAM and the performance you want. From left to right: worst/less performance required to best/more performance required.
WHISPER_MODEL = "turbo"
# ^^^^ tiny: 1GB Vram 10x speed, base: 1GB Vram 7x speed , small: 2GB Vram 4x speed, medium: 5GB Vram 2x speed, large: 10GB Vram 1x speed, turbo: 6GB Vram 8x speed

# ============================================================

VOICES = {
    "fr" : PiperVoice(
        model_file="./ressources/voice/fr_FR-siwis-medium.onnx",
        config_file="./ressources/voice/fr_FR-siwis-medium.onnx.json",
    ),
    "en" : PiperVoice(
        model_file="./ressources/voice/en_US-lessac-high.onnx",
        config_file="./ressources/voice/en_US-lessac-high.onnx.json",
    )
}

file = f"./ressources/AIs"

if not os.path.exists(file):
    with open(file, "w") as f:
        f.write("")

with open(file) as f:
    if not AI_AGENT in f.read():
        try:
            subprocess.run(["ollama", "pull", AI_AGENT], check=True)
            f.write(f"{AI_AGENT}\n")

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

if DEBUG : faulthandler.enable()

ollama_client = AsyncClient()
ollama_sync_client = Client()

response_task = None
interrupt_flag = threading.Event()
playback_finished = threading.Event()
playback_finished.set()
audio_lock = threading.Lock()

p_audio = pyaudio.PyAudio()

engines = [
    PiperEngine(piper_path="./ressources/piper/piper.exe", voice=VOICES["fr"]),
    PiperEngine(piper_path="./ressources/piper/piper.exe", voice=VOICES["fr"]),
]
tts_streams = [TextToAudioStream(e) for e in engines]
current_stream_index = 0

output_stream = None
output_stream_lock = threading.Lock()
current_output_format = None

def ensure_output_stream(engine):
    global output_stream, current_output_format

    fmt, channels, rate = engine.get_stream_info()

    if output_stream is None or (fmt, channels, rate) != current_output_format:
        with output_stream_lock:
            if output_stream is not None:
                output_stream.stop_stream()
                output_stream.close()
            output_stream = p_audio.open(format=fmt, channels=channels, rate=rate, output=True)
            current_output_format = (fmt, channels, rate)

def get_current_stream():
    return tts_streams[current_stream_index]

def switch_stream():
    global current_stream_index
    current_stream_index = 1 - current_stream_index
    return tts_streams[current_stream_index]

def web_search(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=5, region="fr-fr")

        if not results:
            return "Aucun résultats trouvé."
        return "\n\n".join(f"- {r["title"]}: {r["body"]}" for r in results)
    
    except Exception as e:
        return f"Erreur lors de la recherche: {e}"

def read_file(name: str) -> str:
    try:
        with open(os.path.join(SAFE_ROOT), name) as f:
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

    my_stream = switch_stream()  # on bascule sur l'instance "propre" AVANT de commencer
    my_engine = engines[current_stream_index]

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
        response_text = await asyncio.to_thread(_stream_and_speak, messages, my_stream, my_engine)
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

def _stream_and_speak(messages: list, my_stream, engine) -> str:
    playback_finished.clear()
    interrupt_flag.clear()
    response_text = ""

    ensure_output_stream(engine)

    def on_audio_chunk(chunk):
        if interrupt_flag.is_set():
            return
        with output_stream_lock:
            output_stream.write(chunk)

    try:
        stream = ollama_sync_client.chat(model=AI_AGENT, messages=messages, stream=True)

        def text_chunks():
            nonlocal response_text
            
            for chunk in stream:
                if interrupt_flag.is_set():
                    break
                
                content = chunk["message"]["content"]
                print(content, end="", flush=True)
                response_text += content
                yield content

        my_stream.feed(text_chunks())
        my_stream.play(muted=True, on_audio_chunk=on_audio_chunk)

    except Exception as e:
        debug(f"[Erreur _stream_and_speak] {e}")

    finally:
        playback_finished.set()

    return response_text

async def cancel_ai_response():
    global response_task

    if response_task is not None and not response_task.done():
        debug("Annulation de la réponse IA...")
        interrupt_flag.set()

        response_task.cancel()  # on n'attend plus playback_finished : on part sur une autre instance de toute façon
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

async def main():
    global response_task, context

    print("Loading whisper model...")
    whisper_model = whisper.load_model(WHISPER_MODEL)  # chargement une seule fois au démarrage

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

            #debug(f"prediction = {probability}")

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

                command_audio = np.frombuffer(b"".join(frames), dtype=np.int16)
                command_audio_float32 = command_audio.astype(np.float32) / 32768.0  # convertir un int16 [-32768; 32767] en float32 entre -1 et 0.997 qqch

                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, lambda: whisper_model.transcribe(command_audio_float32, fp16=False))

                transcribed_text = result["text"].strip()
                detected_language = result["language"]
                print(f"Result: {transcribed_text}")

                def set_voice(lang: str):
                    voice = VOICES.get(lang, VOICES["en"])  # fallback sur l'anglais si langue inconnue
                    next_index = 1 - current_stream_index
                    engines[next_index].set_voice(voice)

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
        if output_stream is not None:
            output_stream.stop_stream()
            output_stream.close()
        p_audio.terminate()

if __name__ == "__main__":
    asyncio.run(main())