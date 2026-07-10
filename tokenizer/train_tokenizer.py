import sentencepiece as spm

def train_vora_tokenizer():
    input_file = "data/raw/tinyshakespeare.txt"
    model_prefix = "tokenizer/vora_tokenizer"
    vocab_size = 8000
    model_type = "BPE"

    print(f"Training sentencepiece {model_type} tokenizer with vocab size {vocab_size}...")
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3
    )

    # Load vocabulary to get actual size
    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    final_vocab_size = sp.get_piece_size()
    print(f"Tokenizer training complete. Final vocab size: {final_vocab_size}")

if __name__ == "__main__":
    train_vora_tokenizer()
