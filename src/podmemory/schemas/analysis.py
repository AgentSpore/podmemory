from pydantic import BaseModel, StrictBool, model_validator

PUBLIC_CHOICE = "apiaifree:free-ai"
VIREONIX_CHOICE = "vireonix:auto"


class AnalyzeRequest(BaseModel):
    apiaifree_consent: StrictBool = False
    vireonix_consent: StrictBool = False
    url: str = ""
    text: str = ""
    model: str = ""
    source_type: str = ""  # "video", "article", "pdf" — auto-detected if empty

    @model_validator(mode="after")
    def check_consent(self) -> "AnalyzeRequest":
        if self.apiaifree_consent != (self.model == PUBLIC_CHOICE):
            raise ValueError("API AI Free requires explicit selection and consent.")
        if self.vireonix_consent != (self.model == VIREONIX_CHOICE):
            raise ValueError("Vireonix requires explicit selection and consent.")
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
