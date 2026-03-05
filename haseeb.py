import chess
import chess.pgn
import chess.engine
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from tqdm import tqdm

ENGINE_PATH = "stockfish"
DEPTH = 15

engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)

def evaluate_position(board, depth=DEPTH):
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].white().score(mate_score=100000)
    return score

def evaluate_move(board, move, depth=DEPTH):
    before = evaluate_position(board, depth)
    board.push(move)
    after = evaluate_position(board, depth)
    board.pop()
    return before, after, after - before

def best_move(board, depth=DEPTH):
    result = engine.analyse(board, chess.engine.Limit(depth=depth))
    return result["pv"][0]

def move_quality(board, move, depth=DEPTH):
    best = best_move(board, depth)
    board.push(best)
    best_score_after = evaluate_position(board, depth)
    board.pop()

    played_before, played_after, delta = evaluate_move(board, move, depth)
    loss = best_score_after - played_after
    return {
        "best_move": best.uci(),
        "cp_loss": loss
    }

def extract_features(board):
    return np.array([
        len(board.pieces(chess.PAWN, chess.WHITE)) - len(board.pieces(chess.PAWN, chess.BLACK)),
        len(board.pieces(chess.KNIGHT, chess.WHITE)) - len(board.pieces(chess.KNIGHT, chess.BLACK)),
        len(board.pieces(chess.BISHOP, chess.WHITE)) - len(board.pieces(chess.BISHOP, chess.BLACK)),
        len(board.pieces(chess.ROOK, chess.WHITE)) - len(board.pieces(chess.ROOK, chess.BLACK)),
        len(board.pieces(chess.QUEEN, chess.WHITE)) - len(board.pieces(chess.QUEEN, chess.BLACK)),
        int(board.is_check()),
        board.fullmove_number
    ])

def detect_missed_tactic(board, move, depth=DEPTH+3):
    best = best_move(board, depth)
    best_before = evaluate_position(board, depth)
    board.push(best)
    best_after = evaluate_position(board, depth)
    board.pop()
    board.push(move)
    played_after = evaluate_position(board, depth)
    board.pop()
    swing = best_after - played_after
    return swing > 300

def get_opening(game):
    return game.headers.get("ECO"), game.headers.get("Opening")

def run_pipeline(pgn_path):
    games_data = []
    blunder_features = []

    with open(pgn_path) as pgn:
        while True:
            game = chess.pgn.read_game(pgn)
            if game is None:
                break

            board = game.board()
            eco, opening = get_opening(game)
            move_count = 0

            for move in tqdm(game.mainline_moves(), desc="Processing game"):
                move_info = {}
                move_info["eco"] = eco
                move_info["opening"] = opening
                move_info["move_number"] = move_count + 1
                move_info["move"] = move.uci()

                quality = move_quality(board, move)
                move_info.update(quality)

                missed_tactic = detect_missed_tactic(board, move)
                move_info["missed_tactic"] = missed_tactic

                features = extract_features(board)
                move_info["features"] = features
                if quality["cp_loss"] > 300:
                    blunder_features.append(features)

                games_data.append(move_info)
                board.push(move)
                move_count += 1

    engine.quit()
    return games_data, np.array(blunder_features)

def train_weakness_model(blunder_features):
    X = blunder_features
    y = np.ones(len(X))
    clf = RandomForestClassifier(n_estimators=200)
    clf.fit(X, y)
    return clf

def cluster_blunders(blunder_features, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(blunder_features)
    return kmeans

def compute_style_vector(games_data):
    total_moves = len(games_data)
    total_blunders = sum(1 for x in games_data if x["cp_loss"] > 300)
    missed_tactics = sum(1 for x in games_data if x["missed_tactic"])

    aggression = sum(x["features"][3] for x in games_data) / total_moves
    tactical = missed_tactics / total_moves
    positional = 1 - tactical
    time_risk = total_blunders / total_moves
    endgame_strength = sum(x["features"][0] for x in games_data[-20:]) / 20

    return [aggression, tactical, positional, time_risk, endgame_strength]

if __name__ == "__main__":
    pgn_file = "chuss-smasher_all_games.pgn"
    games_data, blunder_features = run_pipeline(pgn_file)

    weakness_model = train_weakness_model(blunder_features)
    blunder_clusters = cluster_blunders(blunder_features)
    style_vector = compute_style_vector(games_data)

    df = pd.DataFrame(games_data)
    df.to_csv("chess_analysis_results.csv", index=False)

    print("Analysis complete!")
    print("Your style vector:", style_vector)