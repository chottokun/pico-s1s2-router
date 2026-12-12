from transformers.configuration_utils import PreTrainedConfig


class PicoIntentConfig(PreTrainedConfig):
    """
    Holds all architecture hyperparameters in a single object.
    """

    # Define model and auto mapping
    model_type = "atto"
    auto_map = {
        "AutoConfig": "configuration_pico_intent.PicoIntentConfig",
        "AutoModel": "modeling_pico_intent.PicoIntentModel",
        "AutoModelForMaskedLM": "modeling_pico_intent.PicoIntentForMaskedLM",
        "AutoModelForSequenceClassification": "modeling_pico_intent.PicoIntentForSequenceClassification",
    }

    def __init__(
        self,
        vocab_size=1_000,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=2048,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.vocab_size = vocab_size
        self.projections = projections
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.embedding_size = embedding_size
        self.pad_token_id = 0

    @classmethod
    def ja_90(cls, **overrides) -> "PicoIntentConfig":
        """Return the canonical PicoIntent-JA-90 preset (90,912 params, 1024-dim)."""
        params = dict(
            vocab_size=3072,
            projections=10,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=1,
            num_hidden_layers=2,
            embedding_size=1024,
        )
        params.update(overrides)
        return cls(**params)
