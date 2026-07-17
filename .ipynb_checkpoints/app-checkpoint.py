import streamlit as st
import re
import pickle
import torch
import torch.nn as nn

st.set_page_config(page_title="Spam Message Detector", page_icon="📩")


# ---- Model definition (must match the training notebook exactly) ----
class SpamClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        mask = (x != 0).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths

        out = self.relu(self.fc1(pooled))
        out = self.dropout(out)
        out = self.fc2(out).squeeze(-1)
        return out


@st.cache_resource
def load_model():
    with open("spam_vocab.pkl", "rb") as f:
        meta = pickle.load(f)

    model = SpamClassifier(
        vocab_size=len(meta["vocab"]),
        embed_dim=meta["embed_dim"],
        hidden_dim=meta["hidden_dim"],
    )
    model.load_state_dict(torch.load("spam_model.pt", map_location="cpu"))
    model.eval()
    return model, meta["vocab"], meta["max_len"]


model, vocab, max_len = load_model()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode(tokens, vocab, max_len):
    ids = [vocab.get(tok, vocab["<UNK>"]) for tok in tokens]
    ids = ids[:max_len]
    ids = ids + [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


def predict(text):
    cleaned = clean_text(text)
    tokens = cleaned.split()
    ids = encode(tokens, vocab, max_len)
    x = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()
    return prob


st.title("📩 Spam Message Detector")
st.caption("Word embeddings trained from random initialization (no pretrained GloVe/BERT).")

message = st.text_area(
    "Paste a text message to check:",
    placeholder="e.g. Congratulations! You've won a free prize, claim now!",
    height=120,
)

if st.button("Check Message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prob_spam = predict(message)

        st.divider()
        if prob_spam >= 0.5:
            st.error(f"### 🚫 Spam — {prob_spam:.1%} confidence")
        else:
            st.success(f"### ✅ Not Spam (Ham) — {(1 - prob_spam):.1%} confidence")

        st.progress(float(prob_spam))
        st.caption(f"Spam probability: {prob_spam:.3f}")

st.divider()
with st.expander("About this model"):
    st.write(
        f"This classifier builds its own vocabulary ({len(vocab):,} words) from the training "
        "data and trains `nn.Embedding` weights from scratch — no pretrained word vectors are "
        "used. Token embeddings are mean-pooled and passed through a small feedforward "
        "classifier. See the training notebook in this repo for the full pipeline."
    )
