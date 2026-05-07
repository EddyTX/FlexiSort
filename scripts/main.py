import subprocess
import sys
import os

def print_menu():
    print("\n=== CONTROL BRAȚ ROBOTIC ===")
    print("1. Sortare automată după culori")
    print("2. Sortare prin gesturi")
    print("3. Sortare vocală")
    print("4. Ieșire")

def run_script(script_name):
    try:
        subprocess.run([sys.executable, script_name])
    except Exception as e:
        print(f"Eroare la rularea scriptului {script_name}: {e}")

def main():
    while True:
        print_menu()
        choice = input("Alege un mod (1-4): ").strip()

        if choice == "1":
            print("Pornire sortare automată după culori...")
            run_script("sortare_automata.py")

        elif choice == "2":
            print("Pornire sortare prin gesturi...")
            run_script("sortare_gesturi.py")

        elif choice == "3":
            print("Pornire sortare vocală...")
            run_script("sortare_vocala.py")

        elif choice == "4":
            print("Închidere aplicație.")
            break

        else:
            print("Opțiune invalidă. Te rog alege între 1 și 4.")

if __name__ == "__main__":
    main()