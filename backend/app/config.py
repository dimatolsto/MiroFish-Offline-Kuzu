"""
Configuration Management
Loads configuration from .env file in project root directory
"""

import os
from dotenv import load_dotenv

# Load .env file from project root
# Path: MiroFish/.env (relative to backend/app/config.py)
project_root_env = os.path.join(os.path.dirname(__file__), '../../.env')

if os.path.exists(project_root_env):
    load_dotenv(project_root_env, override=True)
else:
    # If no .env in root, try to load environment variables (for production)
    load_dotenv(override=True)


def _float_env(key: str, default: float) -> float:
    raw = os.environ.get(key, str(default))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _int_env(key: str, default: int) -> int:
    raw = os.environ.get(key, str(default))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


class Config:
    """Flask configuration class"""

    # Flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY', 'mirofish-secret-key')
    DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() == 'true'

    # JSON configuration - disable ASCII escaping to display Chinese directly (not as \uXXXX)
    JSON_AS_ASCII = False

    # LLM configuration (unified OpenAI format)
    LLM_API_KEY = os.environ.get('LLM_API_KEY')
    LLM_BASE_URL = os.environ.get('LLM_BASE_URL', 'http://localhost:11434/v1')
    LLM_MODEL_NAME = os.environ.get('LLM_MODEL_NAME', 'qwen2.5:32b')

    # Kuzu configuration (embedded DB file path)
    KUZU_DB_PATH = os.environ.get(
        'KUZU_DB_PATH',
        os.path.join(os.path.dirname(__file__), '../uploads/kuzu/mirofish.kuzu')
    )
    # Backward compatibility for legacy modules that still read NEO4J_* fields.
    NEO4J_URI = os.environ.get('NEO4J_URI', '')
    NEO4J_USER = os.environ.get('NEO4J_USER', '')
    NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', '')

    # Embedding configuration
    EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'nomic-embed-text')
    EMBEDDING_BASE_URL = os.environ.get('EMBEDDING_BASE_URL', 'http://localhost:11434')

    # Hybrid search scoring weights
    SEARCH_VECTOR_WEIGHT = _float_env('SEARCH_VECTOR_WEIGHT', 0.5)
    SEARCH_KEYWORD_WEIGHT = _float_env('SEARCH_KEYWORD_WEIGHT', 0.5)
    SEARCH_RRF_K = _int_env('SEARCH_RRF_K', 60)
    SEARCH_BM25_TOP_K = _int_env('SEARCH_BM25_TOP_K', 100)

    # File upload configuration
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '../uploads')
    ALLOWED_EXTENSIONS = {'pdf', 'md', 'txt', 'markdown', 'json'}

    # Text processing configuration
    DEFAULT_CHUNK_SIZE = 500  # Default chunk size
    DEFAULT_CHUNK_OVERLAP = 50  # Default overlap size

    # OASIS simulation configuration
    OASIS_DEFAULT_MAX_ROUNDS = int(os.environ.get('OASIS_DEFAULT_MAX_ROUNDS', '10'))
    OASIS_SIMULATION_DATA_DIR = os.path.join(os.path.dirname(__file__), '../uploads/simulations')

    # OASIS platform available actions configuration
    OASIS_TWITTER_ACTIONS = [
        'CREATE_POST', 'LIKE_POST', 'REPOST', 'FOLLOW', 'DO_NOTHING', 'QUOTE_POST'
    ]
    OASIS_REDDIT_ACTIONS = [
        'LIKE_POST', 'DISLIKE_POST', 'CREATE_POST', 'CREATE_COMMENT',
        'LIKE_COMMENT', 'DISLIKE_COMMENT', 'SEARCH_POSTS', 'SEARCH_USER',
        'TREND', 'REFRESH', 'DO_NOTHING', 'FOLLOW', 'MUTE'
    ]

    # Report Agent configuration
    REPORT_AGENT_MAX_TOOL_CALLS = int(os.environ.get('REPORT_AGENT_MAX_TOOL_CALLS', '5'))
    REPORT_AGENT_MAX_REFLECTION_ROUNDS = int(os.environ.get('REPORT_AGENT_MAX_REFLECTION_ROUNDS', '2'))
    REPORT_AGENT_TEMPERATURE = float(os.environ.get('REPORT_AGENT_TEMPERATURE', '0.5'))

    # OASIS / CAMEL compatibility:
    # Keep visualization features that depend on Neo4j disabled by default.
    OASIS_DISABLE_NEO4J_VISUALIZATION = os.environ.get(
        'OASIS_DISABLE_NEO4J_VISUALIZATION', 'true'
    ).lower() == 'true'

    @classmethod
    def validate(cls):
        """Validate required configuration"""
        errors = []
        if not cls.LLM_API_KEY:
            errors.append("LLM_API_KEY not configured (set to any non-empty value, e.g. 'ollama')")
        if not cls.KUZU_DB_PATH:
            errors.append("KUZU_DB_PATH not configured")
        return errors
