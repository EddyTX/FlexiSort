import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from colorama import Fore, Style
from rapidfuzz import fuzz
import tempfile
import soundfile as sf
import os

fs = 16000
seconds = 3.5

comenzi_preset = {
    "Pick up RED" : ["pick up the red cube", "pick up red", "grab the red cube", "grab red"],
    "Pick up YELLOW": ["pick up the yellow cube", "pick up yellow", "grab the yellow cube", "grab yellow"],
    "Pick up BLUE": ["pick up the blue cube", "pick up blue", "grab the blue cube", "grab blue"],
    "Release RED": ["release the red cube", "release red", "drop the red cube", "drop red"],
    "Release YELLOW": ["release the yellow cube", "release yellow", "drop the yellow cube", "drop yellow"],
    "Release BLUE": ["release the blue cube", "release blue", "drop the blue cube", "drop blue"],
    "Move RIGHT": ["move right", "go right", "turn right"],
    "Move LEFT": ["move left", "go left", "turn left"],
    "Move FORWARD": ["move forward", "go forward", "move ahead", "go ahead"],
    "Move BACKWARD": ["move backward", "go backward", "move back", "go back"],
    "Sort RED": ["sort red", "sort the red cube", "put red in place"],
    "Sort YELLOW": ["sort yellow", "sort the yellow cube", "put yellow in place"],
    "Sort BLUE": ["sort blue", "sort the blue cube", "put blue in place"]
}

def gaseste_comanda(text, prag=75):
    text = text.lower().strip()
    cea_mai_buna = (None, 0)
    for comanda, variante in comenzi_preset.items():
        for varianta in variante:
            scor = fuzz.ratio(text, varianta.lower())
            if scor > cea_mai_buna[1]:
                cea_mai_buna = (comanda, scor)
    return cea_mai_buna[0] if cea_mai_buna[1] >= prag else None

try:
    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
except Exception as e:
    print(f"{Fore.RED}Eroare la inițializarea modelului Whisper: {e}. Asigură-te că modelul 'base' este disponibil și că ai suficientă memorie.{Style.RESET_ALL}")
    whisper_model = None

def listen_for_command(input_device_id, duration_seconds=3.5, sample_rate=16000):
    if whisper_model is None:
        print(f"{Fore.RED}Modelul Whisper nu este disponibil. Nu se poate recunoaște vocea.{Style.RESET_ALL}")
        return None

    print(f"{Fore.CYAN}Vorbește acum...{Style.RESET_ALL}")
    
    transcribed_text = None
    try:
        recording = sd.rec(int(duration_seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32", device=input_device_id)
        sd.wait()
        recording = np.squeeze(recording)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
            sf.write(tmpfile.name, recording, sample_rate)
            segments, _ = whisper_model.transcribe(tmpfile.name, language="en")
            tmpfile.close()
        os.remove(tmpfile.name)

        transcribed_text = "".join([seg.text for seg in segments]).strip().lower()
        print(f"{Fore.WHITE}Ai spus: {transcribed_text}{Style.RESET_ALL}")

    except Exception as e:
        print(f"{Fore.RED}Eroare la înregistrarea/transcrierea audio: {e}. Verifică device-ul de input ({input_device_id}).{Style.RESET_ALL}")
        return None

    if "stop" in transcribed_text:
        print(f"{Fore.YELLOW}Comanda 'stop' detectată. Programul se va opri.{Style.RESET_ALL}")
        return "STOP_PROGRAM"

    comanda_recunoscuta = gaseste_comanda(transcribed_text)
    if comanda_recunoscuta:
        print(f"{Fore.MAGENTA}Acțiune recunoscută: {comanda_recunoscuta}{Style.RESET_ALL}")
        return comanda_recunoscuta
    else:
        print(f"{Fore.LIGHTRED_EX}Comandă necunoscută.{Style.RESET_ALL}")
        return None


if __name__ == "__main__":

    input_device_id_for_test = 1
    print(f"{Fore.BLUE}Pornire sistem de recunoaștere vocală (mod test)...{Style.RESET_ALL}")
    while True:
        command = listen_for_command(input_device_id_for_test)
        if command == "STOP_PROGRAM":
            break
