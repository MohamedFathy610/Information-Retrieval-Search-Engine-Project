# Search Engine Lab

Streamlit app that demonstrates Inverted Index, Positional Index, text processing
(tokenizing, stop-word removal, Porter stemming), Boolean retrieval, phrase queries and Soundex.

## Run
    pip install -r requirements.txt
    streamlit run app.py
    python -m streamlit run app.py

## Files
- `search_engine.py` - all algorithms (no UI code)
- `app.py` - Streamlit interface
- `documents/` - the corpus: every .txt file in this folder is loaded automatically (120 Reuters news items included)

## Query syntax
- The query bar is pinned at the top; results update live when you tick/untick a model (press Enter after typing).
- The query is processed exactly like the documents (tokenize → stop words → Porter stem) and shown.
- All three models can be ticked together; each runs on the same query and results are shown side by side with a summary.
- Boolean: `information AND retrieval`, `index OR search`, `retrieval AND NOT boolean`, `(robert OR rupert) AND index`.
  Precedence: NOT > AND > OR. Two words side by side mean AND.
- Phrase: `positional index` or `"positional index"`
- Soundex: `Ruppert` (or several words)

## Notes
- Positions are counted before stop-word removal, so a phrase like "state of the art" still matches with correct gaps.
- Soundex searches the vocabulary of the original words (not stems).
