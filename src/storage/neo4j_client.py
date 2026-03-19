"""
Neo4j Graph Database Client
=============================
Manages the transaction graph in Neo4j for graph-based AML analytics.

Graph model:
    (:Account)-[:SENT_TO {amount, tx_id, timestamp}]->(:Account)

Usage:
    python -m src.storage.neo4j_client --init
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import os

import click
import yaml
from rich.console import Console

from src.ingestion.schema import Transaction

console = Console()


def load_neo4j_config(config_path: str = "config/database.yaml") -> dict:
    """Load Neo4j configuration from YAML."""
    config_file = Path(config_path)
    if not config_file.exists():
        return {
            "uri": "bolt://localhost:7687",
            "username": "neo4j",
            "password": os.getenv("NEO4J_PASSWORD", ""),
            "database": "neo4j",
        }
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    return config["neo4j"]


class Neo4jClient:
    """
    Neo4j graph database client for AML transaction network analysis.
    
    Graph Schema:
    - Node: Account (account_id, name, risk_tier, country)
    - Edge: SENT_TO (amount, transaction_id, timestamp, is_fraud, tx_type)
    
    Index Setup:
    - Unique constraint on Account.account_id
    - Index on SENT_TO.timestamp
    """

    def __init__(self, config_path: str = "config/database.yaml"):
        config = load_neo4j_config(config_path)
        self.uri = config["uri"]
        self.username = config["username"]
        self.password = config["password"]
        self.database = config.get("database", "neo4j")
        self._driver = None

    def _get_driver(self):
        """Lazy-initialize the Neo4j driver."""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase  # type: ignore

                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                )
                # Test connectivity
                self._driver.verify_connectivity()
                console.print(f"[green]✅ Connected to Neo4j: {self.uri}[/]")
            except Exception as e:
                console.print(f"[red]❌ Neo4j connection failed: {e}[/]")
                self._driver = None
        return self._driver

    def init_schema(self):
        """Create indexes and constraints for the graph schema."""
        driver = self._get_driver()
        if not driver:
            console.print("[yellow]⚠ Cannot init schema — Neo4j not available[/]")
            return

        console.print("[bold]🕸️  Initializing Neo4j graph schema...[/]")

        with driver.session(database=self.database) as session:
            # Unique constraint on Account ID
            session.run(
                "CREATE CONSTRAINT account_id_unique IF NOT EXISTS "
                "FOR (a:Account) REQUIRE a.account_id IS UNIQUE"
            )

            # Index on account risk tier for fast filtering
            session.run(
                "CREATE INDEX account_risk IF NOT EXISTS "
                "FOR (a:Account) ON (a.risk_tier)"
            )

            # Index on transaction relationship timestamp
            session.run(
                "CREATE INDEX sent_to_timestamp IF NOT EXISTS "
                "FOR ()-[r:SENT_TO]-() ON (r.timestamp)"
            )

        console.print("[green]✅ Neo4j schema initialized:[/]")
        console.print("  • Account node constraint (unique account_id)")
        console.print("  • Account risk_tier index")
        console.print("  • SENT_TO timestamp index")

    # ── Transaction Operations ──────────────────────────────────

    def add_transaction(self, tx: Transaction) -> bool:
        """
        Add a transaction to the graph as an edge between accounts.
        Creates Account nodes if they don't exist (MERGE).
        """
        driver = self._get_driver()
        if not driver:
            return False

        query = """
        MERGE (sender:Account {account_id: $sender_id})
        ON CREATE SET sender.name = $sender_name,
                      sender.created_at = datetime()
        SET sender.last_active = datetime($timestamp),
            sender.balance = $sender_new_balance

        MERGE (receiver:Account {account_id: $receiver_id})
        ON CREATE SET receiver.name = $receiver_name,
                      receiver.created_at = datetime()
        SET receiver.last_active = datetime($timestamp),
            receiver.balance = $receiver_new_balance

        CREATE (sender)-[:SENT_TO {
            transaction_id: $tx_id,
            amount: $amount,
            tx_type: $tx_type,
            is_fraud: $is_fraud,
            timestamp: datetime($timestamp),
            step: $step
        }]->(receiver)
        """

        with driver.session(database=self.database) as session:
            session.run(query, {
                "sender_id": tx.sender_id,
                "sender_name": tx.sender_name,
                "sender_new_balance": tx.sender_new_balance,
                "receiver_id": tx.receiver_id,
                "receiver_name": tx.receiver_name,
                "receiver_new_balance": tx.receiver_new_balance,
                "tx_id": tx.transaction_id,
                "amount": tx.amount,
                "tx_type": tx.transaction_type.value,
                "is_fraud": tx.is_fraud,
                "timestamp": tx.timestamp.isoformat(),
                "step": tx.step,
            })
        return True

    def bulk_add_transactions(self, transactions: list[Transaction]) -> int:
        """Batch insert transactions using UNWIND for performance."""
        driver = self._get_driver()
        if not driver:
            return 0

        query = """
        UNWIND $batch AS tx
        MERGE (sender:Account {account_id: tx.sender_id})
        ON CREATE SET sender.name = tx.sender_name,
                      sender.created_at = datetime()
        SET sender.last_active = datetime(tx.timestamp)

        MERGE (receiver:Account {account_id: tx.receiver_id})
        ON CREATE SET receiver.name = tx.receiver_name,
                      receiver.created_at = datetime()
        SET receiver.last_active = datetime(tx.timestamp)

        CREATE (sender)-[:SENT_TO {
            transaction_id: tx.tx_id,
            amount: tx.amount,
            tx_type: tx.tx_type,
            is_fraud: tx.is_fraud,
            timestamp: datetime(tx.timestamp),
            step: tx.step
        }]->(receiver)
        """

        batch = [
            {
                "sender_id": tx.sender_id,
                "sender_name": tx.sender_name,
                "receiver_id": tx.receiver_id,
                "receiver_name": tx.receiver_name,
                "tx_id": tx.transaction_id,
                "amount": tx.amount,
                "tx_type": tx.transaction_type.value,
                "is_fraud": tx.is_fraud,
                "timestamp": tx.timestamp.isoformat(),
                "step": tx.step,
            }
            for tx in transactions
        ]

        # Process in chunks of 1000
        chunk_size = 1000
        total = 0
        for i in range(0, len(batch), chunk_size):
            chunk = batch[i : i + chunk_size]
            with driver.session(database=self.database) as session:
                session.run(query, {"batch": chunk})
            total += len(chunk)

        return total

    # ── Graph Queries ───────────────────────────────────────────

    def get_account_counterparties(
        self, account_id: str, direction: str = "both", limit: int = 50
    ) -> list[dict]:
        """
        Find all counterparties of an account.
        
        Args:
            account_id: The account to query.
            direction: "sent" (outgoing), "received" (incoming), or "both".
            limit: Max results.
        
        Returns:
            List of counterparty dicts with total_amount and tx_count.
        """
        driver = self._get_driver()
        if not driver:
            return []

        if direction == "sent":
            query = """
            MATCH (a:Account {account_id: $account_id})-[r:SENT_TO]->(b:Account)
            WITH b, sum(r.amount) AS total_amount, count(r) AS tx_count
            RETURN b.account_id AS counterparty, total_amount, tx_count
            ORDER BY total_amount DESC
            LIMIT $limit
            """
        elif direction == "received":
            query = """
            MATCH (b:Account)-[r:SENT_TO]->(a:Account {account_id: $account_id})
            WITH b, sum(r.amount) AS total_amount, count(r) AS tx_count
            RETURN b.account_id AS counterparty, total_amount, tx_count
            ORDER BY total_amount DESC
            LIMIT $limit
            """
        else:
            query = """
            MATCH (a:Account {account_id: $account_id})-[r:SENT_TO]-(b:Account)
            WITH b, sum(r.amount) AS total_amount, count(r) AS tx_count
            RETURN b.account_id AS counterparty, total_amount, tx_count
            ORDER BY total_amount DESC
            LIMIT $limit
            """

        with driver.session(database=self.database) as session:
            result = session.run(query, {"account_id": account_id, "limit": limit})
            return [dict(record) for record in result]

    def find_transaction_chains(
        self,
        account_id: str,
        max_depth: int = 5,
        min_amount: float = 1000.0,
    ) -> list[dict]:
        """
        Find transaction chains (layering patterns) starting from an account.
        
        Returns paths of the form: A → B → C → D (up to max_depth hops).
        """
        driver = self._get_driver()
        if not driver:
            return []

        query = f"""
        MATCH path = (start:Account {{account_id: $account_id}})
              -[:SENT_TO*1..{max_depth}]->(end:Account)
        WHERE ALL(r IN relationships(path) WHERE r.amount >= $min_amount)
        RETURN [n IN nodes(path) | n.account_id] AS chain,
               [r IN relationships(path) | r.amount] AS amounts,
               length(path) AS hops
        ORDER BY hops DESC
        LIMIT 20
        """

        with driver.session(database=self.database) as session:
            result = session.run(query, {
                "account_id": account_id,
                "min_amount": min_amount,
            })
            return [dict(record) for record in result]

    def detect_circular_flows(
        self, min_amount: float = 5000.0, max_depth: int = 6
    ) -> list[dict]:
        """
        Detect round-trip/circular transaction flows (A → ... → A).
        This is a key AML typology for money laundering.
        """
        driver = self._get_driver()
        if not driver:
            return []

        query = f"""
        MATCH path = (start:Account)-[:SENT_TO*2..{max_depth}]->(start)
        WHERE ALL(r IN relationships(path) WHERE r.amount >= $min_amount)
        RETURN start.account_id AS account,
               [n IN nodes(path) | n.account_id] AS cycle,
               [r IN relationships(path) | r.amount] AS amounts,
               length(path) AS cycle_length
        ORDER BY cycle_length DESC
        LIMIT 10
        """

        with driver.session(database=self.database) as session:
            result = session.run(query, {"min_amount": min_amount})
            return [dict(record) for record in result]

    def get_graph_stats(self) -> dict:
        """Get high-level graph statistics."""
        driver = self._get_driver()
        if not driver:
            return {"status": "disconnected"}

        with driver.session(database=self.database) as session:
            node_count = session.run(
                "MATCH (n:Account) RETURN count(n) AS count"
            ).single()["count"]

            edge_count = session.run(
                "MATCH ()-[r:SENT_TO]->() RETURN count(r) AS count"
            ).single()["count"]

            fraud_edges = session.run(
                "MATCH ()-[r:SENT_TO {is_fraud: true}]->() RETURN count(r) AS count"
            ).single()["count"]

            return {
                "total_accounts": node_count,
                "total_edges": edge_count,
                "fraud_edges": fraud_edges,
                "avg_degree": edge_count / max(node_count, 1),
            }

    def close(self):
        """Close the Neo4j driver."""
        if self._driver:
            self._driver.close()
            console.print("[green]Neo4j driver closed.[/]")


# ── CLI Entrypoint ──────────────────────────────────────────────────

@click.command()
@click.option("--init", "do_init", is_flag=True, help="Initialize graph schema")
@click.option("--stats", "do_stats", is_flag=True, help="Show graph statistics")
@click.option("--load-sample", is_flag=True, help="Load sample data into graph")
@click.option("--sample-size", default=1000, type=int, help="Number of sample records")
@click.option("--cycles", is_flag=True, help="Detect circular flows")
def main(do_init: bool, do_stats: bool, load_sample: bool, sample_size: int, cycles: bool):
    """Neo4j graph database management CLI."""
    console.print("\n[bold]🕸️  AML Neo4j Graph Client[/]\n")

    client = Neo4jClient()

    try:
        if do_init:
            client.init_schema()

        if load_sample:
            from src.ingestion.paysim_generator import generate_synthetic_transactions

            console.print(f"[bold]Loading {sample_size:,} transactions into graph...[/]")
            transactions = list(generate_synthetic_transactions(num_records=sample_size))
            count = client.bulk_add_transactions(transactions)
            console.print(f"[green]✅ Added {count:,} transaction edges[/]")

        if do_stats:
            stats = client.get_graph_stats()
            console.print("\n[bold]📊 Graph Statistics[/]")
            for key, value in stats.items():
                if isinstance(value, float):
                    console.print(f"  {key}: {value:.2f}")
                else:
                    console.print(f"  {key}: {value:,}")

        if cycles:
            console.print("\n[bold]🔄 Detecting circular flows...[/]")
            results = client.detect_circular_flows()
            if results:
                for r in results:
                    console.print(f"  Cycle: {' → '.join(r['cycle'])}")
                    console.print(f"  Amounts: {r['amounts']}")
            else:
                console.print("  No circular flows detected.")

    finally:
        client.close()


if __name__ == "__main__":
    main()
