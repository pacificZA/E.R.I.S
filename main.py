import whisper, pyaudio, numpy as np, asyncio, os, threading, faulthandler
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

INPUT_DEVICE = 2

COMMAND_DURATION = 10 # time in seconds to record after the wake word is detected
MAX_CONTEXT = 20 # include both user, assistant, tools and system messages in the context. So always put it more than you want it to remember.

WAKE_MODEL = "eris_v1" # name of the model in ressources/model/ folder. You can train your own model with nanowakeword and put it in this folder to get a custom wake word detector.
WAKE_SENSIBILITY = 0.95 # make the model more or less sensitive to the wake word (closer to 1 is less sensitive). 0.95 is a good compromise between false positives and false negatives.

AI_AGENT = "qwen3:1.7b" 
# ^^^^ SmolLM3-3B || qwen3:1.7b || qwen3.5:4b || depending of your VRAM and the performance you want. From left to right: worst/less performance required to best/more performance required.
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

tts_streams = [
    TextToAudioStream(PiperEngine(piper_path="./ressources/piper/piper.exe", voice=VOICES["fr"])),
    TextToAudioStream(PiperEngine(piper_path="./ressources/piper/piper.exe", voice=VOICES["fr"])),
]
current_stream_index = 0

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
        return f"Erreur lors de la recherche : {e}"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Recherche des informations actuelles ou récentes sur internet (météo, actualités, faits récents, etc.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "La requête de recherche"}
                },
                "required": ["query"]
            }
        }   
    },
]

AVAILABLE_FUNCTIONS = {
    "web_search": web_search
}

async def ask_ai(question: str):
    global context

    added_context = False

    my_stream = switch_stream()  # on bascule sur l'instance "propre" AVANT de commencer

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
        response_text = await asyncio.to_thread(_stream_and_speak, messages, my_stream)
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

def _stream_and_speak(messages: list, my_stream) -> str:
    playback_finished.clear()
    interrupt_flag.clear()
    response_text = ""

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
        my_stream.play()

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

        def _stop():
            with audio_lock:
                get_current_stream().stop()

        try:
            await asyncio.to_thread(_stop)
        except Exception:
            pass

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

    p = pyaudio.PyAudio()

    input_device = INPUT_DEVICE
    if input_device == 0:
        print("\n=== Périphériques audio disponibles ===")

        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            print(f"[{i}] {info['name']} | Entrées: {info['maxInputChannels']} | Sorties: {info['maxOutputChannels']} | Sample rate: {info['defaultSampleRate']}")

        default_input = p.get_default_input_device_info()
        print("\n=== Entrée par défaut ===")
        print(f"Index : {default_input['index']}")
        print(f"Nom   : {default_input['name']}")

        input_device = int(input("Use which Entry ?\n> "))

    stream = p.open(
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
                    tts_streams[next_index].engine.set_voice(voice)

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
        p.terminate()

if __name__ == "__main__":
    asyncio.run(main())