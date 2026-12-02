FROM sha256:29a2de2d093f5d8e35e067e7a64c404a0e39bb800a56e0498676e43b8a3ec7c3
LABEL dsv41.tokenizer.upstream="6cddaa4dd48c6494433765f318ff6efcbc5e9be0"
COPY apply.py pins.json 0001-tokenize-client-content-as-text.patch /opt/dsv41/tokenizer-special/
RUN python3 -B /opt/dsv41/tokenizer-special/apply.py && python3 -B /opt/dsv41/tokenizer-special/apply.py --verify
