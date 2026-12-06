import re
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator
from pydantic import model_validator


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=256)
    role: str = Field(min_length=1, max_length=24)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Name is required.")
        return value.strip()

    @field_validator("email")
    @classmethod
    def email_must_be_valid(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Enter a valid email address.")
        return value


class SetupInstructorRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=256)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("Name is required.")
        return value.strip()

    @field_validator("email")
    @classmethod
    def email_must_be_valid(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Enter a valid email address.")
        return value


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("email")
    @classmethod
    def email_must_be_valid(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Enter a valid email address.")
        return value


QuizQuestionType = Literal["mcq", "true_false", "short_answer"]
QuizDifficulty = Literal["easy", "medium", "hard"]
QuizLanguage = Literal["ar", "en"]
QuizSourceType = Literal["transcript", "slide_ocr", "both"]


class QuizRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    question_count: int = Field(default=10, ge=1, le=30)
    question_types: list[QuizQuestionType] = Field(
        default_factory=lambda: ["mcq", "true_false", "short_answer"],
        min_length=1,
        max_length=3,
    )
    difficulty: QuizDifficulty = "medium"
    language: QuizLanguage = "en"
    chapter_scope: list[str] = Field(default_factory=list, max_length=100)
    transcript_segments: list[dict[str, Any]] | None = Field(default=None, max_length=20000)
    chapters: list[dict[str, Any]] = Field(default_factory=list, max_length=500)

    @field_validator("question_types")
    @classmethod
    def question_types_must_be_unique(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Question types must not be repeated.")
        return value


class QuestionOption(BaseModel):
    option_id: Literal["A", "B", "C", "D"]
    text: str = Field(min_length=1, max_length=1000)


class QuizQuestion(BaseModel):
    id: int = Field(ge=1)
    question: str = Field(min_length=1, max_length=2000)
    question_type: QuizQuestionType
    options: list[QuestionOption] = Field(default_factory=list, max_length=4)
    correct_answer: str = Field(min_length=1, max_length=1000)
    explanation: str = Field(min_length=1, max_length=4000)
    timestamp_start: float = Field(ge=0, le=86400)
    timestamp_formatted: str = Field(pattern=r"^(?:\d{2,}:)?\d{2}:\d{2}$")
    source_type: QuizSourceType

    @model_validator(mode="after")
    def validate_answer_shape(self):
        if self.question_type == "mcq":
            expected_ids = ["A", "B", "C", "D"]
            if [option.option_id for option in self.options] != expected_ids:
                raise ValueError("Multiple-choice questions require options A, B, C, and D in order.")
            if self.correct_answer not in expected_ids:
                raise ValueError("Multiple-choice correct_answer must be an option ID.")
        elif self.question_type == "true_false":
            if self.options:
                raise ValueError("True/false questions do not use options.")
            if self.correct_answer not in ("True", "False"):
                raise ValueError("True/false correct_answer must be True or False.")
        elif self.options:
            raise ValueError("Short-answer questions do not use options.")
        return self


class QuizResponse(BaseModel):
    video_id: str
    generated_at: str
    difficulty: QuizDifficulty
    language: QuizLanguage
    chapter_scope: list[str] = Field(default_factory=list)
    provider: str
    model: str
    questions: list[QuizQuestion] = Field(min_length=1, max_length=30)


class AISlideDeckRequest(BaseModel):
    slide_count: int = Field(default=8, ge=4, le=20)
    language: Literal["auto", "en", "ar"] = "auto"
    include_video_frames: bool = True
    external_processing_consent: bool = False
    transcript_segments: list[dict[str, Any]] | None = Field(default=None, max_length=20000)
    chapters: list[dict[str, Any]] = Field(default_factory=list, max_length=500)
    ocr_data: list[dict[str, Any]] = Field(default_factory=list, max_length=20000)


class AISlideDeckResponse(BaseModel):
    video_id: str
    title: str
    slide_count: int = Field(ge=4, le=20)
    provider: str
    model: str
    pdf_url: str
    frame_count: int = Field(ge=0)
    notice: str | None = None
