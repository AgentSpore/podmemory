from pydantic import BaseModel, StrictBool, model_validator

VIREONIX_CHOICE = "vireonix:auto"
LLM7_PREFIX = "llm7:"


class AnalyzeRequest(BaseModel):
    vireonix_consent: StrictBool = False
    llm7_consent: StrictBool = False
    url: str = ""
    text: str = ""
    model: str = ""
    source_type: str = ""  # "video", "article", "pdf" — auto-detected if empty

    @model_validator(mode="after")
    def check_consent(self) -> "AnalyzeRequest":
        if self.vireonix_consent != (self.model == VIREONIX_CHOICE):
            raise ValueError("Vireonix requires explicit selection and consent.")
        if self.llm7_consent != self.model.startswith(LLM7_PREFIX):
            raise ValueError("LLM7 requires explicit selection and consent.")
        if self.llm7_consent and self.url:
            raise ValueError("LLM7 accepts extracted text only, not URLs.")
        return self


class Flashcard(BaseModel):
    q: str
    a: str


class Timestamp(BaseModel):
    time: str
    label: str


class VocabTerm(BaseModel):
    term: str
    definition: str


class AnkiExportRequest(BaseModel):
    title: str = "PodMemory Export"
    flashcards: list[Flashcard]


class AnalysisResponse(BaseModel):
    title: str
    tldr: str
    key_insights: list[str]
    flashcards: list[Flashcard]
    timestamps: list[Timestamp] = []
    action_items: list[str] = []
    tags: list[str] = []
    difficulty: str = "intermediate"
    source_type: str = ""  # "video", "article", "pdf", "text"
    vocabulary: list[VocabTerm] = []  # key terms + definitions (for articles/books)
    quotes: list[str] = []  # notable quotes worth remembering
    model_used: str = ""
    transcript_source: str = ""
    transcript_language: str = ""
    transcript_length: int = 0
