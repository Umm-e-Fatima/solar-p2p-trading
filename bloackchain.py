import hashlib
import json
from datetime import datetime


class Block:
    """One block = one recorded trade, linked to the previous block by its hash."""

    def __init__(self, index, data, previous_hash, timestamp=None):
        self.index = index
        self.timestamp = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.data = data                    # e.g. seller, buyer, kwh, price
        self.previous_hash = previous_hash
        self.hash = self.compute_hash()

    def compute_hash(self):
        content = json.dumps(
            {
                "index": self.index,
                "timestamp": self.timestamp,
                "data": self.data,
                "previous_hash": self.previous_hash,
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()


class Blockchain:
    """A simple simulated blockchain (hash chain) for recording energy trades."""

    def __init__(self):
        self.chain = [Block(0, {"note": "Genesis block"}, "0")]

    def last_block(self):
        return self.chain[-1]

    def add_block(self, data):
        block = Block(len(self.chain), data, self.last_block().hash)
        self.chain.append(block)
        return block

    def is_valid(self):
        """Return (True, message) if the chain is intact, else (False, message)."""
        for i in range(1, len(self.chain)):
            current, previous = self.chain[i], self.chain[i - 1]
            if current.hash != current.compute_hash():
                return False, f"Block {i} was changed (its data no longer matches its hash)"
            if current.previous_hash != previous.hash:
                return False, f"Block {i} is not linked to block {i - 1}"
        return True, "Chain is valid"

    def to_table(self):
        """Rows for showing the ledger in a table (Streamlit)."""
        rows = []
        for b in self.chain:
            rows.append({
                "Block": b.index,
                "Time": b.timestamp,
                "Data": json.dumps(b.data),
                "Previous hash": b.previous_hash[:10] + "...",
                "Hash": b.hash[:10] + "...",
            })
        return rows


if __name__ == "__main__":
    # Quick test: run  python blockchain.py
    bc = Blockchain()
    bc.add_block({"seller": "House A", "buyer": "House B", "kwh": 2.5, "price_per_kwh": 30, "total": 75.0})
    bc.add_block({"seller": "House A", "buyer": "House C", "kwh": 1.0, "price_per_kwh": 30, "total": 30.0})

    for row in bc.to_table():
        print(row)

    print("\nBefore tampering:", bc.is_valid())

    bc.chain[1].data["kwh"] = 99          # someone edits an old trade
    print("After tampering: ", bc.is_valid())