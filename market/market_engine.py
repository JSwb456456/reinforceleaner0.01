"""

Polymarket-style prediction market engine.

Uses the RL agent's confidence as the market maker's probability.

"""

import time

import uuid

from dataclasses import dataclass, field

from typing import Dict, List, Optional

import config





@dataclass

class Bet:

    id: str

    user: str

    direction: str          # "UP" or "DOWN"

    amount: float

    odds_at_entry: float    # probability at time of bet

    timestamp: float

    resolved: bool = False

    payout: float = 0.0

    won: Optional[bool] = None





@dataclass

class Market:

    id: str

    open_time: float

    close_time: float       # 5 min from open

    entry_price: float

    ai_prediction: str      # "UP" or "DOWN"

    ai_confidence: float    # 0.5 - 1.0

    prob_up: float          # current market probability for UP

    prob_down: float

    pool_up: float = 0.0    # total money bet on UP

    pool_down: float = 0.0

    bets: List[Bet] = field(default_factory=list)

    resolved: bool = False

    result: Optional[str] = None

    close_price: Optional[float] = None





class MarketEngine:

    """Manages prediction markets for 5-min BTC candles."""



    def __init__(self):

        self.active_market: Optional[Market] = None

        self.history: List[Market] = []

        self.user_balances: Dict[str, float] = {}



    def create_market(

        self,

        entry_price: float,

        ai_prediction: str,

        ai_confidence: float

    ) -> Market:

        """Create a new 5-min prediction market."""

        now = time.time()

        market = Market(

            id=str(uuid.uuid4())[:8],

            open_time=now,

            close_time=now + 300,  # 5 minutes

            entry_price=entry_price,

            ai_prediction=ai_prediction,

            ai_confidence=ai_confidence,

            prob_up=ai_confidence if ai_prediction == "UP" else 1 - ai_confidence,

            prob_down=ai_confidence if ai_prediction == "DOWN" else 1 - ai_confidence,

        )

        self.active_market = market

        print(f"[MARKET] New market {market.id}: AI predicts {ai_prediction} "

              f"({ai_confidence:.1%}) | Entry: ${entry_price:,.2f}")

        return market



    def place_bet(self, user: str, direction: str, amount: float) -> Optional[Bet]:

        """Place a bet on the active market."""

        if not self.active_market or self.active_market.resolved:

            return None



        if time.time() > self.active_market.close_time - 30:

            print("[MARKET] Betting closed (< 30s remaining)")

            return None



        if direction not in ("UP", "DOWN"):

            return None



        # Initialize user balance

        if user not in self.user_balances:

            self.user_balances[user] = 10000.0  # starting balance



        if self.user_balances[user] < amount:

            return None



        # Deduct from balance

        self.user_balances[user] -= amount



        odds = self.active_market.prob_up if direction == "UP" else self.active_market.prob_down



        bet = Bet(

            id=str(uuid.uuid4())[:8],

            user=user,

            direction=direction,

            amount=amount,

            odds_at_entry=odds,

            timestamp=time.time()

        )



        self.active_market.bets.append(bet)



        # Update pool

        if direction == "UP":

            self.active_market.pool_up += amount

        else:

            self.active_market.pool_down += amount



        # Recalculate probabilities based on pool weights + AI prior

        self._recalc_odds()



        print(f"[MARKET] {user} bet ${amount:.2f} on {direction} (odds: {odds:.1%})")

        return bet



    def _recalc_odds(self):

        """Recalculate market odds using pool-weighted average with AI prior."""

        m = self.active_market

        total_pool = m.pool_up + m.pool_down



        if total_pool == 0:

            return



        # Market-implied probability

        market_prob_up = m.pool_up / total_pool

        # Blend with AI prediction (70% AI, 30% market)

        blended_up = 0.7 * (m.ai_confidence if m.ai_prediction == "UP" else 1 - m.ai_confidence) + 0.3 * market_prob_up

        m.prob_up = np.clip(blended_up, 0.05, 0.95)

        m.prob_down = 1 - m.prob_up



    def resolve_market(self, close_price: float) -> Market:

        """Resolve the active market with the actual closing price."""

        m = self.active_market

        if not m or m.resolved:

            return m



        m.close_price = close_price

        m.resolved = True



        price_change = close_price - m.entry_price

        m.result = "UP" if price_change > 0 else "DOWN"



        total_pool = m.pool_up + m.pool_down

        fee = total_pool * config.MARKET_FEE

        payout_pool = total_pool - fee



        # Pay out winners

        winning_pool = m.pool_up if m.result == "UP" else m.pool_down

        for bet in m.bets:

            if bet.direction == m.result:

                bet.won = True

                if winning_pool > 0:

                    bet.payout = (bet.amount / winning_pool) * payout_pool

                else:

                    bet.payout = bet.amount

                self.user_balances[bet.user] = self.user_balances.get(bet.user, 0) + bet.payout

            else:

                bet.won = False

                bet.payout = 0.0

            bet.resolved = True



        ai_correct = m.ai_prediction == m.result

        print(f"[MARKET] Resolved {m.id}: Result={m.result} "

              f"(${m.entry_price:,.2f} -> ${close_price:,.2f}) "

              f"| AI {'Correct' if ai_correct else 'Wrong'}")



        self.history.append(m)

        self.active_market = None

        return m



    def get_ai_stats(self) -> dict:

        """Get AI prediction accuracy from history."""

        if not self.history:

            return {"total": 0, "correct": 0, "accuracy": 0.0}



        total = len(self.history)

        correct = sum(1 for m in self.history if m.ai_prediction == m.result)

        return {

            "total": total,

            "correct": correct,

            "accuracy": correct / total if total > 0 else 0.0,

            "recent_10": self._recent_accuracy(10)

        }



    def _recent_accuracy(self, n: int) -> float:

        recent = self.history[-n:]

        if not recent:

            return 0.0

        correct = sum(1 for m in recent if m.ai_prediction == m.result)

        return correct / len(recent)



    def get_market_state(self) -> dict:

        """Get current market state for the frontend."""

        m = self.active_market

        if not m:

            return {"active": False}



        remaining = max(0, m.close_time - time.time())

        return {

            "active": True,

            "market_id": m.id,

            "entry_price": m.entry_price,

            "ai_prediction": m.ai_prediction,

            "ai_confidence": m.ai_confidence,

            "prob_up": m.prob_up,

            "prob_down": m.prob_down,

            "pool_up": m.pool_up,

            "pool_down": m.pool_down,

            "total_bets": len(m.bets),

            "time_remaining": remaining,

            "resolved": m.resolved

        }





import numpy as np  # needed for _recalc_odds



# Singleton

market_engine = MarketEngine()
