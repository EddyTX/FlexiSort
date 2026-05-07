from flask import Flask, render_template, redirect, url_for, request
import subprocess
import psutil
import os
import time

app = Flask(__name__)

active_processes = {}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {
    "sortare_automata": os.path.join(BASE_DIR, "scripts", "sortare_automata.py"),
    "sortare_gesturi": os.path.join(BASE_DIR, "scripts", "sortare_gesturi.py"),
    "sortare_vocala": os.path.join(BASE_DIR, "scripts", "sortare_vocala.py")
}

def is_script_running(script_name_key):
    """Checks if a specific script (by its key name) is currently running via this app."""
    proc = active_processes.get(script_name_key)
    if proc and proc.poll() is None:
        return True
    return False

def stop_script(script_name_key):
    """Stops a specific script if it's running and managed by this app."""
    proc = active_processes.get(script_name_key)
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
            if proc.poll() is None:
                proc.kill()
                print(f"Forcibly killed {script_name_key}")
            print(f"Stopped {script_name_key}")
        except Exception as e:
            print(f"Error stopping {script_name_key}: {e}")
        del active_processes[script_name_key]

@app.route("/")
def index():

    status = {key: is_script_running(key) for key in SCRIPTS.keys()}
    return render_template("index.html", script_status=status)

@app.route("/toggle/<script_name_key>")
def toggle_script(script_name_key):
    script_path = SCRIPTS.get(script_name_key)
    if not script_path:
        return "Script necunoscut", 404

    if is_script_running(script_name_key):

        stop_script(script_name_key)
    else:

        print(f"Starting {script_name_key}...")
        try:

            proc = subprocess.Popen(["python3", script_path])
            active_processes[script_name_key] = proc
            print(f"{script_name_key} started (PID: {proc.pid})")
        except Exception as e:
            print(f"Error starting {script_name_key}: {e}")

    return redirect(url_for("index"))

@app.route("/stop_all")
def stop_all():
    print("Stopping all active scripts...")
    scripts_to_stop = list(active_processes.keys())
    for script_name_key in scripts_to_stop:
        stop_script(script_name_key)
        time.sleep(0.5)
    print("All active scripts stopped.")
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)