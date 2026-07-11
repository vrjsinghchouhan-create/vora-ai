import sentencepiece as spm

def test_tokenizer():
    model_path = "tokenizer/vora_tokenizer.model"
    sp = spm.SentencePieceProcessor()
    try:
        sp.load(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    sentence = "To be, or not to be, that is the question."

    # Encode
    encoded_ids = sp.encode_as_ids(sentence)

    # Decode
    decoded_sentence = sp.decode_ids(encoded_ids)

    # Compare
    matches = (sentence == decoded_sentence)

    print(f"Original sentence: {sentence}")
    print(f"Encoded token IDs: {encoded_ids}")
    print(f"Decoded sentence: {decoded_sentence}")
    print(f"Decoded matches original: {matches}")

if __name__ == "__main__":
    test_tokenizer()
