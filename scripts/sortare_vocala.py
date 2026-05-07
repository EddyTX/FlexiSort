import voice
import controlbrat_voice
import time
import sounddevice as sd
from colorama import Fore, Style

VOICE_INPUT_DEVICE_ID = 1
AUDIO_DURATION_SECONDS = 3.5
AUDIO_SAMPLE_RATE = 16000

COMMAND_MAPPING = {
    "Pick up RED": {'target_color': 'rosu', 'action_type': 'pick_up'},
    "Pick up YELLOW": {'target_color': 'galben', 'action_type': 'pick_up'},
    "Pick up BLUE": {'target_color': 'albastru', 'action_type': 'pick_up'},
    "Sort RED": {'target_color': 'rosu', 'action_type': 'sortat_rosu'},
    "Sort YELLOW": {'target_color': 'galben', 'action_type': 'sortat_galben'},
    "Sort BLUE": {'target_color': 'albastru', 'action_type': 'sortat_albastru'},
    "Release RED": {'target_color': 'rosu', 'action_type': 'release'},
    "Release YELLOW": {'target_color': 'galben', 'action_type': 'release'},
    "Release BLUE": {'target_color': 'albastru', 'action_type': 'release'},
    "Move RIGHT": {'target_color': None, 'action_type': 'move_right'},
    "Move LEFT": {'target_color': None, 'action_type': 'move_left'},
    "Move FORWARD": {'target_color': None, 'action_type': 'move_forward'},
    "Move BACKWARD": {'target_color': None, 'action_type': 'move_backward'},
}

def find_audio_input_device():
    """Cercă să găsească un dispozitiv de intrare audio. (Această funcție nu va mai fi apelată pentru a seta VOICE_INPUT_DEVICE_ID)"""
    try:
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        
        if not input_devices:
            print(f"{Fore.RED}Nu s-au găsit dispozitive de intrare audio. Verifică conexiunea microfonului.{Style.RESET_ALL}")
            return None

        print(f"{Fore.GREEN}Dispozitive de intrare audio disponibile:{Style.RESET_ALL}")
        for i, dev in enumerate(input_devices):
            print(f"  {dev['index']}: {dev['name']} ({dev['max_input_channels']} in)")

        default_input = sd.default.device[0]
        if default_input is not None and default_input in [d['index'] for d in input_devices]:
            print(f"{Fore.GREEN}Dispozitivul implicit detectat: {sd.query_devices(default_input)['name']} (index {default_input}){Style.RESET_ALL}")
            return default_input
        else:
            print(f"{Fore.YELLOW}Dispozitivul implicit nu este valid. Primul dispozitiv disponibil: {input_devices[0]['name']} (index {input_devices[0]['index']}){Style.RESET_ALL}")
            return input_devices[0]['index']

    except Exception as e:
        print(f"{Fore.RED}Eroare la detectarea dispozitivelor audio: {e}. Asigură-te că PortAudio este instalat corect.{Style.RESET_ALL}")
        return None

def main():
    global VOICE_INPUT_DEVICE_ID
    print(f"{Fore.BLUE}Pornire sistem integrat de control vocal și robotic...{Style.RESET_ALL}")
    try:
        controlbrat_voice.init_camera_and_vision()
    except Exception as e:
        print(f"{Fore.RED}Eroare la inițializarea camerei: {e}. Verifică conexiunea camerei și permisiunile.{Style.RESET_ALL}")
        return
    try:
        sd.query_devices(VOICE_INPUT_DEVICE_ID)
        print(f"{Fore.GREEN}Dispozitivul de intrare audio setat manual la indexul {VOICE_INPUT_DEVICE_ID}: {sd.query_devices(VOICE_INPUT_DEVICE_ID)['name']}{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}Eroare: Dispozitivul audio cu indexul {VOICE_INPUT_DEVICE_ID} nu este valid sau nu este disponibil. {e}.{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Încearcă să rulezi `python -c \"import sounddevice as sd; print(sd.query_devices())\"` pentru a vedea dispozitivele disponibile.{Style.RESET_ALL}")
        return
    current_arm_target_color = None
    try:
        while True:
            if controlbrat_voice.is_arm_busy:
                time.sleep(0.5) 
                controlbrat_voice.process_vision_frame(target_color=current_arm_target_color)
                continue
            command = voice.listen_for_command(VOICE_INPUT_DEVICE_ID, AUDIO_DURATION_SECONDS, AUDIO_SAMPLE_RATE)
            
            if command == "STOP_PROGRAM":
                break

            if command in COMMAND_MAPPING:
                mapping_info = COMMAND_MAPPING[command]
                current_arm_target_color = mapping_info['target_color']
                action_type = mapping_info['action_type']

                if current_arm_target_color is not None and ('pick_up' in action_type or 'sortat' in action_type):
                    print(f"{Fore.BLUE}Comandă vocală activă: '{command}'. Caut obiect '{current_arm_target_color}'...{Style.RESET_ALL}")
                    controlbrat_voice.process_vision_frame(target_color=current_arm_target_color)

                elif 'move_' in action_type:
                    print(f"{Fore.BLUE}Comandă vocală activă: '{command}'. Executare mișcare braț...{Style.RESET_ALL}")
                    print(f"{Fore.YELLOW}Mișcarea '{action_type}' nu este încă implementată complet.{Style.RESET_ALL}")
                elif 'release' in action_type:
                    print(f"{Fore.BLUE}Comandă vocală activă: '{command}'. Executare eliberare obiect...{Style.RESET_ALL}")
                    print(f"{Fore.YELLOW}Acțiunea de eliberare nu este implementată complet ca acțiune independentă vizual.{Style.RESET_ALL}")            
                else:
                    print(f"{Fore.YELLOW}Comanda '{command}' a fost recunoscută, dar nu necesită detecție vizuală de obiecte sau acțiunea brațului.{Style.RESET_ALL}")
            else:
                controlbrat_voice.process_vision_frame(target_color=None)
            time.sleep(0.1) 
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Program întrerupt de utilizator.{Style.RESET_ALL}")
    finally:
        controlbrat_voice.cleanup_camera_and_vision()
        print(f"{Fore.BLUE}Sistem integrat oprit.{Style.RESET_ALL}")
        
if __name__ == "__main__":
    main()