import os
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("NEMOGUARDRAILS_LLM_FRAMEWORK", "langchain")

from nemoguardrails import LLMRails, RailsConfig

rails_config = RailsConfig.from_path("guardrails")
rails = LLMRails(rails_config)
