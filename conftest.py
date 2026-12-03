"""Tests use the JSON course files so they run without network or Supabase keys."""
import os

os.environ["COURSE_SOURCE"] = "json"
