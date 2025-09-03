import json
import os
import webbrowser

DB_PATH = os.path.join(os.path.dirname(__file__), "tab_database.json")

def load_tab_map():
    with open(DB_PATH, "r") as f:
        return json.load(f)

def open_tabs_for_user(name):
    tab_map = load_tab_map()
    tabs = tab_map.get(name.lower())
    if tabs:
        print(f"Opening tabs for {name}...")
        for url in tabs:
            webbrowser.open(url)
    else:
        print(f"No tabs mapped for {name}.")
