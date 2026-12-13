"""Force every test to run offline and deterministic, regardless of your .env."""
import os

os.environ["LLM_PROVIDER"] = "none"
os.environ["EMBEDDING_PROVIDER"] = "hash"