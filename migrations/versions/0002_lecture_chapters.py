"""Persist generated semantic chapters per lecture.

Revision ID: 0002_lecture_chapters
Revises: 0001_durable_job_table
"""

from alembic import op

from lms_models import GeneratedLectureChapters


revision = "0002_lecture_chapters"
down_revision = "0001_durable_job_table"
branch_labels = None
depends_on = None


def upgrade():
    GeneratedLectureChapters.__table__.create(op.get_bind(), checkfirst=True)


def downgrade():
    GeneratedLectureChapters.__table__.drop(op.get_bind(), checkfirst=True)
