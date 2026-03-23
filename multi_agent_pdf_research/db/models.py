"""
SQLAlchemy models for the document metadata database.
"""

from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    DateTime, Boolean, ForeignKey, JSON
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


class Document(Base):
    """Indexed PDF document."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(64), unique=True, nullable=False, index=True)
    file_name = Column(String(512), nullable=False)
    file_path = Column(String(1024), nullable=False)
    file_size_kb = Column(Float, default=0)
    page_count = Column(Integer, default=0)
    total_words = Column(Integer, default=0)
    total_chunks = Column(Integer, default=0)
    keywords = Column(JSON, default=list)
    status = Column(String(20), default="indexed")  # indexed, failed, pending
    indexed_at = Column(DateTime, default=datetime.utcnow)
    metadata_extra = Column(JSON, default=dict)

    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Document {self.file_name} ({self.total_chunks} chunks)>"


class Chunk(Base):
    """A text chunk from a document."""
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_id = Column(String(64), unique=True, nullable=False, index=True)
    doc_id = Column(String(64), ForeignKey("documents.doc_id"), nullable=False)
    page_num = Column(Integer, default=0)
    text = Column(Text, nullable=False)
    word_count = Column(Integer, default=0)
    char_start = Column(Integer, default=0)
    char_end = Column(Integer, default=0)
    embedding_idx = Column(Integer, default=-1)  # index in FAISS
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")

    def __repr__(self):
        return f"<Chunk {self.chunk_id} ({self.word_count}w)>"


class AgentConfig(Base):
    """Agent Setup Table — central registry for agent configuration."""
    __tablename__ = "agent_configs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_name = Column(String(64), unique=True, nullable=False)
    agent_type = Column(String(32), nullable=False)  # librarian, researcher, analyst
    description = Column(String(512), default="")
    is_active = Column(Boolean, default=True)
    config = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        status = "active" if self.is_active else "inactive"
        return f"<AgentConfig {self.agent_name} ({self.agent_type}) [{status}]>"


class AnalysisLog(Base):
    """Log of analysis runs."""
    __tablename__ = "analysis_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text, nullable=False)
    mode = Column(String(20), nullable=False)  # analyze, summarize, compare, develop
    llm_provider = Column(String(32), default="")
    model_name = Column(String(128), default="")
    chunks_used = Column(Integer, default=0)
    result_preview = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db(db_url: str = "sqlite:///research.db") -> sessionmaker:
    """Initialize database and return a session factory."""
    engine = create_engine(db_url, echo=False)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    return Session
