import time

class AttentionScorer:
    def __init__(self):
        self.score = 100
        self.head_away_start = None
        self.last_penalty = 0

    def update(self, head_away, blink, multiple_faces):
        now = time.time()

        # Sustained head away
        if head_away:
            if self.head_away_start is None:
                self.head_away_start = now

            if now - self.head_away_start >= 2:
                if now - self.last_penalty >= 5:
                    self.score -= 5
                    self.last_penalty = now
        else:
            self.head_away_start = None

        # Blink (very mild)
        if blink:
            self.score -= 0.2

        # Multiple faces
        if multiple_faces and now - self.last_penalty >= 5:
            self.score -= 10
            self.last_penalty = now

        self.score = max(0, min(100, self.score))
        return self.score
