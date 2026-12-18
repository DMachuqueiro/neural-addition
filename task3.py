"""Parte 3: dados, arquitetura LSTM, treino e previsão autorregressiva.

A preparação dos dados reutiliza as funções partilhadas do toolkit do grupo.
Importar este módulo não executa treino nem grava resultados.
"""

import re

import numpy as np
import torch
from torch import nn


# Preparação dos dados

def get_char2ind_map():
    '''Creates a mapping from characters to integer indices for the addition dataset.

    Returns:
    --------
    Dictionary mapping str → int.
        Maps each char to its position in the vocabulary.
    '''
    # Vocabulário de caracteres suportados pelo modelo.
    char2ind_map = {}
    for i in range(10):
        char2ind_map[str(i)] = i
    char2ind_map['+'] = 10
    char2ind_map['='] = 11
    char2ind_map['.'] = 12  # Token especial: fim da expressão (EOS).
    char2ind_map['#'] = 13  # Token de padding para expressões de comprimentos diferentes.

    return char2ind_map

def make_addition_expressions(N, max_operand_digits=2, seed=123):
    '''Generates arithmetic expressions involving the addition operator and two `max_operand_digits` digit operands.
    By default, each operand is a non-negative integer of at most 2 digits,
    so the largest sum that can be included is 99+99=198.

    Includes the special characters:
    - '.' to indicate the end of an expression has been reached. int code = 12.
    - '#' to pad an expression so that all expressions have the same length in chars. int code = 13.

    Parameters:
    -----------
    N: int.
        Number of expressions to draw. Repeated expressions are skipped,
        so the returned list may contain fewer than N expressions.
    max_operand_digits: int.
        Maximum number of digits of each positive integer operand.
        For example if max_operand_digits=1, 9+1=10 would be possible, but not 90+1=91.
    seed: int.
        Random seed that controls the reproducability of generated expressions.

    Returns:
    --------
    Python list of list of chars (str).
        The unique fixed-length addition expressions, in the order they were drawn.
        Each expression is represented as a list of chars.
        For example: 47+51=98 is represented as: ['4', '7', '+', '5', '1', '=', '9', '8', '.', '#']
    '''
    # Maior valor permitido para cada operando.
    max_operand = int(max_operand_digits*'9')

    # Comprimento máximo da expressão, em caracteres.
    addition_eq_len = 2  # Operador de adição e sinal de igualdade.
    addition_eq_len += 2*max_operand_digits  # Dois operandos com o número máximo de dígitos.
    addition_eq_len += len(str(max_operand+max_operand))  # Número máximo de dígitos da soma.
    addition_eq_len += 1  # Posição reservada ao token EOS.

    # Geração dos operandos e cálculo das somas de referência.
    rng = np.random.default_rng(seed)
    operands = rng.integers(low=0, high=max_operand+1, size=(N, 2))
    answers = np.sum(operands, axis=1)

    expressions = []
    seen = set()
    for i in range(N):
        # Construção da expressão no formato '2+3=5.'.
        expression = f'{operands[i][0]}+{operands[i][1]}={answers[i]}.'
        # Padding à direita para uniformizar o comprimento das expressões.
        expression = f'{expression:#<{addition_eq_len}}'
        if expression in seen:
            continue
        seen.add(expression)
        expressions.append(list(expression))

    print(f'First {min(5, len(expressions))}/{len(expressions)} expressions:')
    for expression in expressions[:5]:
        print(' ', expression)

    return expressions


def make_addition_samples_and_labels(expressionLists, char2ind_map):
    '''Makes the addition dataset int-coded samples and labels. The labels (y_int) are lists of each next char in each
    addition expression. The samples (x_int) are just each char in each addition expression.

    NOTE: The samples cannot include the last char in each expression (bc there is no next char).

    Parameters:
    -----------
    expressionLists: Python list of lists of chars (str).
        The fixed-length addition expressions. Each expression represented as a list of chars.
        Example of one sublist: ['4', '7', '+', '5', '1', '=', '9', '8', '.', '#']
    char2ind_map: Dictionary mapping str → int.
        Maps each char to its position in the vocabulary.

    Returns:
    --------
    x_int: Python list of list of int. len(x_int)=len(y_int).
        The int-coded chars in each addition expression.
    y_int: Python list of list of int. len(x_int)=len(y_int).
        The int-coded labels/targets for each addition expression (i.e. the next chars).
    '''
    x_int = []
    y_int = []

    for expression in expressionLists:
        encoded_expression = []

        # Codificação de cada carácter pelo respetivo índice.
        for char in expression:
            encoded_expression.append(char2ind_map[char])

        # A cada entrada corresponde o caracter seguinte como alvo.
        x_int.append(encoded_expression[:-1])
        y_int.append(encoded_expression[1:])

    return x_int, y_int

   


def make_ind2char_mapping(char2ind_map):
    '''Makes the dictionary that maps int index → char (str).

    Parameters:
    -----------
    char2ind_map: Dictionary mapping str → int.
        Maps each char to its position in the vocabulary.

    Returns:
    --------
    Dictionary mapping int → str.
        Maps ints back into the original chars in the vocabulary.
    '''
    ind2char_map = {}

    # Inversão do mapeamento entre caracteres e índices.
    for char in char2ind_map:
        index = char2ind_map[char]
        ind2char_map[index] = char

    return ind2char_map


def make_train_val_split(x, y, val_prop=0.1):
    '''Splits the sequences and associated labels into training and validation sets.

    Parameters:
    -----------
    x: Python list of list of int.
        Each expression is int-coded.
    y: Python list of list of int.
        Target/label for each int-coded token in `x`. Each expression is int-coded.
    val_prop: float.
        The proportion of the data to be used for validation. Assumed to be the last portion of `x` and `y`.

    Returns:
    --------
    x_train: torch.tensor 
        Training set tokens.
    y_train: torch.tensor 
        Training set labels.
    x_val: torch.tensor
        Validation set tokens.
    y_val: torch.tensor
        Validation set labels.
    '''
    n_val = int(len(x) * val_prop)
    n_train = len(x) - n_val

    # Conversão das listas em tensores de inteiros do PyTorch.
    x = torch.tensor(x, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)

    # Divisão consistente das entradas e dos respetivos alvos.
    x_train = x[:n_train]
    y_train = y[:n_train]
    x_val = x[n_train:]
    y_val = y[n_train:]

    return x_train, y_train, x_val, y_val


def get_addition_dataset(N, max_operand_digits=2, seed=1, val_prop=0.1):
    '''Automates the process of generating and preprocessing the Addition dataset.

    Parameters:
    -----------
    N: int.
        Number of expressions to draw. Duplicate expressions are skipped, so fewer
        than N samples may be returned across the training and validation sets.
    max_operand_digits: int.
        Maximum number of digits of each positive integer operand.
        For example if max_operand_digits=1, 9+1=10 would be possible, but not 90+1=91.
    seed: int.
        Random seed that controls the reproducability of generated expressions.
    val_prop: float.
        The proportion of the data to be used for validation. Assumed to be the last portion of `x` and `y`.

    Returns:
    --------
    x_train: torch.tensor
        Training set tokens.
    y_train: torch.tensor
        Training set labels.
    x_val: torch.tensor 
        Validation set tokens.
    y_val: torch.tensor
        Validation set labels.
    '''
    char2ind_map = get_char2ind_map()

    # Geração das expressões com os parâmetros recebidos.
    expressions = make_addition_expressions(N, max_operand_digits, seed)

    x_int, y_int = make_addition_samples_and_labels(expressions, char2ind_map)

    # Separação dos exemplos de treino e validação.
    x_train, y_train, x_val, y_val = make_train_val_split(x_int, y_int, val_prop)

    return x_train, y_train, x_val, y_val


# Task 3.1 — Arquitetura

class RNNAdder(nn.Module):
    """Produz logits do próximo carácter em cada posição da sequência.

    Args:
        vocab_size: Número de caracteres no vocabulário de caracteres.
        hidden_size: Dimensão dos embeddings e dos estados internos da LSTM.
        padding_idx: Índice do carácter de padding (char2ind_map['#']).

    A LSTM é unidirecional: cada saída depende apenas do prefixo já lido.
    Não há treino nem geração de respostas nesta classe (Tasks 3.2 e 3.3).
    """

    def __init__(self, vocab_size, hidden_size=128, padding_idx=None):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            padding_idx=padding_idx,
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Recebe inteiros [B, T] e devolve logits [B, T, vocab_size]."""
        embeddings = self.embedding(input_ids)  # [B, T, hidden_size]
        hidden_states, _ = self.lstm(embeddings)  # [B, T, hidden_size]
        logits = self.linear(hidden_states)  # [B, T, vocab_size]
        return logits


# Task 3.2 — Ciclo de treino e validação

def run_epoch_rnn(model, loader, criterion, device, pad_idx, equals_idx, optimizer=None, grad_norm_clip=1.0):
    """Treinar ou validar uma época sobre pares (x, y) já alinhados."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    total_answer_tokens = 0
    correct_answer_tokens = 0

    with torch.set_grad_enabled(is_training):
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            valid_mask = y_batch != pad_idx
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            # x e y já foram deslocados por make_addition_samples_and_labels.
            logits = model(x_batch)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y_batch.reshape(-1))
            if is_training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_norm_clip)
                optimizer.step()

            predictions = logits.detach().argmax(dim=-1)
            n_valid = valid_mask.sum().item()
            total_loss += loss.item() * n_valid
            total_tokens += n_valid
            correct_tokens += ((predictions == y_batch) & valid_mask).sum().item()
            # Na posição de '=' o alvo é o primeiro dígito da resposta.
            answer_mask = (x_batch == equals_idx).cumsum(dim=1).gt(0) & valid_mask
            total_answer_tokens += answer_mask.sum().item()
            correct_answer_tokens += ((predictions == y_batch) & answer_mask).sum().item()

    return {
        'loss': total_loss / total_tokens,
        'token_accuracy': correct_tokens / total_tokens,
        'answer_token_accuracy': correct_answer_tokens / total_answer_tokens,
    }


# Task 3.3 — Geração autorregressiva

@torch.no_grad()
def predict(
    model,
    problem,
    char2idx,
    idx2char,
    seq_max_len,
    output_max_len,
    *,
    return_details=False,
):
    """Gerar a resposta a um prefixo como '12+34=', sem consultar a soma.

    A resposta devolvida exclui o EOS '.'. Com return_details=True, devolve
    também se houve EOS, a razão de paragem e quantos tokens foram gerados.
    Previsões inválidas (por exemplo '#') são mantidas para avaliação honesta.
    """
    if not isinstance(problem, str) or re.fullmatch(r"[0-9]+\+[0-9]+=", problem) is None:
        raise ValueError("O problema deve ter o formato '12+34=', sem a resposta.")
    if output_max_len < 1:
        raise ValueError("output_max_len deve ser positivo.")
    if seq_max_len <= len(problem):
        raise ValueError("seq_max_len deve deixar espaço para gerar a resposta.")

    device = next(model.parameters()).device
    current_seq = [char2idx[char] for char in problem]
    pad_idx = char2idx['#']
    eos_idx = char2idx['.']
    answer = []
    eos_reached = False
    stop_reason = 'output_limit'
    generated_tokens = 0
    was_training = model.training
    model.eval()

    try:
        for _ in range(output_max_len):
            if len(current_seq) >= seq_max_len:
                stop_reason = 'context_limit'
                break

            # O padding é temporário: não faz parte do prefixo real.
            padded_seq = current_seq + [pad_idx] * (seq_max_len - len(current_seq))
            input_ids = torch.tensor([padded_seq], dtype=torch.long, device=device)
            logits = model(input_ids)

            # Previsão do próximo carácter a partir da última posição real.
            next_idx = logits[0, len(current_seq) - 1].argmax().item()
            generated_tokens += 1
            if next_idx == eos_idx:
                eos_reached = True
                stop_reason = 'eos'
                break

            answer.append(idx2char[next_idx])
            current_seq.append(next_idx)
    finally:
        model.train(was_training)

    result = ''.join(answer)
    if return_details:
        return {
            'answer': result,
            'eos_reached': eos_reached,
            'stop_reason': stop_reason,
            'generated_tokens': generated_tokens,
        }
    return result
