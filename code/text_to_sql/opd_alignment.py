import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate

import torch


def token_bytes(tokenizer):
    decoder = json.loads(tokenizer.backend_tokenizer.to_str())["decoder"]
    if decoder["type"] == "ByteLevel":
        alphabet = [*range(33, 127), *range(161, 173), *range(174, 256)]
        padded = sorted(set(range(256)) - set(alphabet))
        symbols = dict(zip(map(chr, [*alphabet, *range(256, 256 + len(padded))]), alphabet + padded, strict=True))

        def piece(value):
            return bytes(symbols[char] for char in value) if all(char in symbols for char in value) else b""

    elif decoder == {"type": "Sequence", "decoders": [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"},
    ]}:
        def piece(value):
            if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", value):
                return bytes.fromhex(value[3:5])
            return value.replace("▁", " ").encode("utf-8")

    else:
        raise ValueError("Unsupported tokenizer decoder for byte-aligned OPD")
    special = set(tokenizer.all_special_ids)
    return {index: piece(value) for value, index in tokenizer.get_vocab().items() if index not in special}


def token_spans(ids, vocab):
    if not ids:
        return b"", []
    pieces = [vocab.get(index, b"") for index in ids]
    if not all(pieces):
        return None, []
    end = list(accumulate(map(len, pieces)))
    return b"".join(pieces), list(zip([0, *end[:-1]], end, strict=True))


@dataclass
class TokenProjection:
    shared: torch.Tensor
    eos: torch.Tensor
    residual: torch.Tensor

    @classmethod
    def build(cls, vocab_size, shared, eos, device):
        residual = sorted(set(range(vocab_size)) - set(shared) - set(eos))
        return cls(*(torch.tensor(ids, dtype=torch.long, device=device) for ids in (shared, eos, residual)))

    def log_probs(self, logits):
        logits = logits.float()
        return torch.cat([
            logits.index_select(-1, self.shared),
            logits.index_select(-1, self.eos).logsumexp(-1, keepdim=True),
            logits.index_select(-1, self.residual).logsumexp(-1, keepdim=True),
        ], dim=-1) - logits.logsumexp(-1, keepdim=True)


class SharedByteTokenAlignment:
    def __init__(self, student_tokenizer, teacher_tokenizer, student, teacher, student_eos):
        self.teacher_tokenizer = teacher_tokenizer
        self.student_eos = set(student_eos)
        teacher_eos = teacher.generation_config.eos_token_id
        self.teacher_eos = [teacher_eos] if isinstance(teacher_eos, int) else list(teacher_eos or [])
        if not self.teacher_eos:
            raise ValueError("The cross-tokenizer teacher needs at least one EOS token ID")
        self.student_vocab = token_bytes(student_tokenizer)
        self.teacher_vocab = token_bytes(teacher_tokenizer)
        same_bytes = self.shared_pieces(self.student_vocab, self.teacher_vocab, self.student_eos, self.teacher_eos)
        self.student_projection = TokenProjection.build(
            student.config.get_text_config().vocab_size, [pair[0] for pair in same_bytes],
            sorted(self.student_eos), student.device,
        )
        self.teacher_projection = TokenProjection.build(
            teacher.config.get_text_config().vocab_size, [pair[1] for pair in same_bytes],
            self.teacher_eos, teacher.device,
        )

    @staticmethod
    def shared_pieces(student, teacher, student_eos, teacher_eos):
        def unique(vocab, eos):
            counts = Counter(piece for index, piece in vocab.items() if piece and index not in eos)
            return {piece: index for index, piece in vocab.items() if counts[piece] == 1 and index not in eos}

        student = unique(student, student_eos)
        teacher = unique(teacher, teacher_eos)
        shared = sorted(student.keys() & teacher.keys())
        if not shared:
            raise ValueError("Teacher and student have no exact shared token byte strings")
        return [(student[piece], teacher[piece]) for piece in shared]

    def align(self, prompt_ids, completion_ids, texts):
        teacher_ids = self.teacher_tokenizer(texts, add_special_tokens=False)["input_ids"]
        sequences, pairs = [], []
        for row, (prompt, student, teacher, text) in enumerate(zip(prompt_ids, completion_ids, teacher_ids, texts, strict=True)):
            eos = student[-1] in self.student_eos
            answer = student[:-1] if eos else student
            expected = text.encode("utf-8")
            student_raw, student_offsets = token_spans(answer, self.student_vocab)
            teacher_raw, teacher_offsets = token_spans(teacher, self.teacher_vocab)
            sequences.append(prompt + teacher)
            if student_raw != expected or teacher_raw != expected:
                continue
            teacher_at = {span: index for index, span in enumerate(teacher_offsets)}
            matches = [(index, teacher_at[span]) for index, span in enumerate(student_offsets) if span in teacher_at]
            if eos:
                matches.append((len(answer), len(teacher)))
            pairs.extend((row, left, len(prompt) + right - 1) for left, right in matches)
        return sequences, pairs

    def response_kl(self, student_logits, teacher, teacher_prompts, completions, texts):
        sequences, pairs = self.align(teacher_prompts, completions, texts)
        if not pairs:
            raise RuntimeError("This OPD microbatch has no byte-aligned completion positions")
        teacher_positions = sorted({position for _, _, position in pairs})
        teacher_at = {position: index for index, position in enumerate(teacher_positions)}
        batch_ids = [index for index, _, _ in pairs]
        teacher_inputs = self.teacher_tokenizer.pad(
            {"input_ids": sequences}, padding=True, padding_side="right", return_tensors="pt",
        ).to(teacher.device)
        with torch.no_grad():
            teacher_scores = teacher(
                **teacher_inputs, use_cache=False, logits_to_keep=torch.tensor(teacher_positions, device=teacher.device),
            ).logits[batch_ids, [teacher_at[position] for _, _, position in pairs]]
            teacher_logp = self.teacher_projection.log_probs(teacher_scores)
        student_scores = student_logits[batch_ids, [index for _, index, _ in pairs]]
        student_logp = self.student_projection.log_probs(student_scores)
        divergence = (student_logp.exp() * (student_logp - teacher_logp.to(student_logp.device))).sum(-1)
        rows = torch.tensor(batch_ids, dtype=torch.long, device=student_logp.device)
        counts = torch.bincount(rows, minlength=len(texts))
        totals = divergence.new_zeros(len(texts)).scatter_add_(0, rows, divergence)
        return totals / counts.clamp_min(1), counts.tolist()
