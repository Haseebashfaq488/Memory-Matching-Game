import requests
import time

USERNAME = "chuss-smasher"
BASE_ARCHIVE_URL = f"https://api.chess.com/pub/player/{USERNAME}/games/archives"

HEADERS = {
    "User-Agent": "ChessAnalyticsProject (F230761@cfd.nu.edu.pk)"
}

def fetch_archives():
    resp = requests.get(BASE_ARCHIVE_URL, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()["archives"]

def fetch_games_from_archive(url):
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()["games"]

def save_games_to_pgn(all_games):
    with open(f"{USERNAME}_all_games.pgn", "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(g["pgn"] + "\n\n")

def main():
    archives = fetch_archives()
    print(f"Found {len(archives)} months.")

    all_games = []

    for i, archive_url in enumerate(archives):
        print(f"Fetching {i+1}/{len(archives)}")
        games = fetch_games_from_archive(archive_url)
        all_games.extend(games)
        time.sleep(1)

    print(f"Total games: {len(all_games)}")
    save_games_to_pgn(all_games)
    print("Saved successfully.")

if __name__ == "__main__":
    main()