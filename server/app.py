"""

Flask + SocketIO server for the Polymarket-style UI.

"""

import time

import threading

import json

import numpy as np

from flask import Flask, render_template, request, jsonify

from flask_socketio import SocketIO, emit



import config

from data.fetcher import fetcher

from data.features import feature_engineer

from agent.dqn_agent import DQNAgent

from market.market_engine import market_engine



app = Flask(__name__)

app.config["SECRET_KEY"] = config.SECRET_KEY

socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")



# Global agent

agent = DQNAgent()

agent.load()





# ─── Routes ─────────────────────────────────────────────

@app.route("/")

def index():

    return render_template("index.html")





@app.route("/api/market")

def api_market():

    return jsonify(market_engine.get_market_state())





@app.route("/api/stats")

def api_stats():

    return jsonify(market_engine.get_ai_stats())





@app.route("/api/history")

def api_history():

    history = []

    for m in market_engine.history[-50:]:

        history.append({

            "id": m.id,

            "entry_price": m.entry_price,

            "close_price": m.close_price,

            "result": m.result,

            "ai_prediction": m.ai_prediction,

            "ai_correct": m.ai_prediction == m.result,

            "ai_confidence": m.ai_confidence,

        })

    return jsonify(history)





@app.route("/api/bet", methods=["POST"])

def api_bet():

    data = request.json

    user = data.get("user", "anon")

    direction = data.get("direction", "UP")

    amount = float(data.get("amount", 10))



    bet = market_engine.place_bet(user, direction, amount)

    if bet:

        socketio.emit("market_update", market_engine.get_market_state())

        return jsonify({"success": True, "bet_id": bet.id})

    return jsonify({"success": False, "error": "Could not place bet"}), 400





@app.route("/api/balance/<user>")

def api_balance(user):

    balance = market_engine.user_balances.get(user, 10000.0)

    return jsonify({"user": user, "balance": balance})





# ─── SocketIO Events ────────────────────────────────────

@socketio.on("connect")

def on_connect():

    emit("market_update", market_engine.get_market_state())

    emit("stats_update", market_engine.get_ai_stats())





# ─── Background Market Loop ─────────────────────────────

def market_loop():

    """

    Continuous loop:

    1. Fetch latest data

    2. Get AI prediction

    3. Open market for 5 min

    4. Resolve with actual price

    5. Repeat

    """

    print("[SERVER] Starting market loop...")

    time.sleep(3)  # wait for server startup



    while True:

        try:

            # ── Get current state ──

            df = fetcher.fetch_latest(n=config.LOOKBACK_BARS + 50)

            df_features = feature_engineer.compute(df)



            if len(df_features) < config.LOOKBACK_BARS:

                print("[SERVER] Not enough data, waiting...")

                time.sleep(30)

                continue



            # ── AI Prediction ──

            state = feature_engineer.get_state(

                df_features, len(df_features) - 1, config.LOOKBACK_BARS

            )

            prediction = agent.get_prediction_probs(state)



            entry_price = fetcher.get_current_price()



            # ── Create Market ──

            market = market_engine.create_market(

                entry_price=entry_price,

                ai_prediction=prediction["prediction"],

                ai_confidence=prediction["confidence"]

            )



            # Broadcast to clients

            socketio.emit("new_market", {

                **market_engine.get_market_state(),

                "prediction_probs": prediction

            })



            # ── Wait for candle close (5 min) ──

            print(f"[SERVER] Market open — waiting 5 minutes...")

            for remaining in range(300, 0, -1):

                time.sleep(1)

                if remaining % 30 == 0:

                    socketio.emit("market_update", {

                        **market_engine.get_market_state(),

                        "time_remaining": remaining

                    })



            # ── Resolve ──

            close_price = fetcher.get_current_price()

            resolved = market_engine.resolve_market(close_price)



            socketio.emit("market_resolved", {

                "market_id": resolved.id,

                "entry_price": resolved.entry_price,

                "close_price": resolved.close_price,

                "result": resolved.result,

                "ai_prediction": resolved.ai_prediction,

                "ai_correct": resolved.ai_prediction == resolved.result,

                "stats": market_engine.get_ai_stats()

            })



            # Brief pause before next market

            time.sleep(5)



        except Exception as e:

            print(f"[SERVER] Error in market loop: {e}")

            import traceback

            traceback.print_exc()

            time.sleep(30)





def start_market_thread():

    thread = threading.Thread(target=market_loop, daemon=True)

    thread.start()





# Start background thread when app starts

start_market_thread()
