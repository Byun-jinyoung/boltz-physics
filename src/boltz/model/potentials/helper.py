"""Helper utilities for potential computations."""

from typing import Any, Dict, Optional

import numpy as np
import torch
from rdkit import Chem

from boltz.data import const


def prepare_tensor(
    value,
    dtype: torch.dtype,
    name: str
) -> Optional[torch.Tensor]:
    """Convert supported array-like objects to tensors; accepts optional inputs.

    Args:
        value: Input value to convert (Tensor, ndarray, list, tuple, or None)
        dtype: Target torch dtype for the output tensor
        name: Name of the tensor (used in error messages)

    Returns:
        Converted tensor with batch dimension squeezed, or None if input is None

    Raises:
        TypeError: If value type is not supported
    """
    if value is None:
        return None

    if isinstance(value, torch.Tensor):
        tensor = value.to(dtype)
    elif isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value).to(dtype)
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            return torch.tensor([], dtype=dtype)
        tensor = torch.tensor(value, dtype=dtype)
    else:
        raise TypeError(f"Unsupported type for {name}: {type(value)!r}")

    # Handle potential batch dimension: squeeze leading singleton if present.
    if tensor.dim() > 1:
        tensor = tensor.squeeze(0)

    return tensor


def ensure_1d(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure tensor is 1-dimensional, squeezing batch dimension if present.

    Args:
        tensor: Input tensor to validate

    Returns:
        1D tensor

    Raises:
        ValueError: If tensor cannot be converted to 1D shape
    """
    if tensor.dim() == 1:
        return tensor
    if tensor.dim() == 2 and tensor.shape[0] == 1:
        return tensor.squeeze(0)
    raise ValueError(f"Expected 1D tensor, got shape {tuple(tensor.shape)}")


def safe_device_transfer(tensor: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
    """Safely transfer tensor to target device.

    Args:
        tensor: Input tensor (can be None)
        device: Target device

    Returns:
        Tensor on target device, or None if input is None
    """
    if tensor is None:
        return None
    return tensor.to(device=device)



# ========================================
# Feature Decoding Functions: Decode feature tensors from the featurizer
# ========================================
def _decode_atom_to_token(feats: Dict, device: torch.device, n_heavy: int) -> torch.Tensor:
    """Extract atom-to-token mapping from features.

    Expected shape: (n_atoms, num_tokens+1) one-hot encoded.
    Maps each atom to its parent residue/token.
    """
    atom_to_token = feats.get("atom_to_token")

    # Handle batch dimension
    if atom_to_token.dim() > 2:
        atom_to_token = atom_to_token.squeeze(0)

    # Validate shape: (n_atoms, num_tokens+1)
    if atom_to_token.dim() != 2:
        raise ValueError(
            f"atom_to_token must be rank-2 after squeezing batch dimension, got shape {tuple(atom_to_token.shape)}"
        )

    if atom_to_token.shape[0] < n_heavy:
        raise ValueError(
            f"atom_to_token rows ({atom_to_token.shape[0]}) < n_heavy ({n_heavy})."
        )

    return atom_to_token[:n_heavy].to(device=device)


def _decode_atom_names(feats: Dict, n_heavy: int) -> Optional[Any]:
    """
    Decode atom names from one-hot encoded character tensors.
    """
    atom_name_chars = feats.get("ref_atom_name_chars") # [B, n_heavy, 4, 64]
    if atom_name_chars is None:
        return None

    # Handle batch dimension
    if atom_name_chars.dim() == 4:
        atom_name_chars = atom_name_chars[0]

    # Validate shape: (n_atoms, max_chars, vocab_size)
    if atom_name_chars.dim() != 3 or atom_name_chars.shape[1] != 4:
        return None

    # Vectorized decoding: (n_heavy, 4) -> character indices
    char_indices = atom_name_chars[:n_heavy].argmax(dim=-1)  # (n_heavy, 4)

    # Convert to numpy for efficient string operations
    char_indices_np = char_indices.cpu().numpy()

    # Decode all atoms at once
    names = []
    for atom_chars in char_indices_np:
        # Filter out padding (idx=0) and convert to ASCII
        chars = [chr(idx + 32) for idx in atom_chars if idx > 0]
        names.append("".join(chars).strip().upper())

    return names if names else None


def _decode_residue_names(feats: Dict, num_residues: int) -> Optional[Any]:
    """Decode residue names from one-hot encoded residue type tensors.
    """
    res_type = feats.get("res_type")
    if res_type is None:
        return None

    # Handle batch dimension
    if res_type.dim() == 3:
        res_type = res_type[0]

    # Validate shape: (n_residues, vocab_size)
    if res_type.dim() != 2:
        return None

    # Vectorized decoding: (num_residues,) -> token indices
    token_indices = res_type[:num_residues].argmax(dim=-1)  # (num_residues,)

    # Convert to numpy for efficient lookups
    token_indices_np = token_indices.cpu().numpy()

    # Decode all residues at once using list comprehension
    # const is imported at top-level: from boltz.data import const
    names = [
        const.tokens[idx] if 0 <= idx < len(const.tokens) else "UNK"
        for idx in token_indices_np
    ]
    return names


def _decode_chain_ids(feats: Dict, atom_to_token: torch.Tensor, n_heavy: int) -> Optional[Any]:
    """Decode chain IDs from asym_id features.

    Args:
        feats: Feature dictionary containing 'asym_id'
        atom_to_token: Atom-to-token mapping tensor
        n_heavy: Number of heavy atoms

    Returns:
        List of chain IDs (e.g., ["A", "A", "B", ...])
    """
    asym_id = feats.get("asym_id")
    if asym_id.dim() == 2:
        asym_id = asym_id[0]

    if atom_to_token.shape[0] < n_heavy:
        return None

    token_indices = atom_to_token[:n_heavy].argmax(dim=-1).to(dtype=torch.long)
    chain_indices = asym_id.to(dtype=torch.long).index_select(0, token_indices)

    return [chr(ord("A") + (int(idx) % 26)) for idx in chain_indices]

def _decode_elements(feats: Dict, n_heavy: int) -> Optional[Any]:
    """Decode atomic numbers from one-hot encoded element tensors.

    Expected shape: (n_atoms, 128) where 128 is the element vocabulary size.
    Returns atomic numbers (1=H, 6=C, 7=N, 8=O, etc.) as integers.

    Args:
        feats: Feature dictionary containing 'ref_element'
        n_heavy: Number of heavy atoms to decode

    Returns:
        List of atomic numbers, or None if ref_element is missing/invalid
    """
    ref_element = feats.get("ref_element")
    if ref_element is None:
        return None

    # Handle batch dimension
    if ref_element.dim() == 3:
        ref_element = ref_element[0]

    # Validate shape: (n_atoms, vocab_size=128)
    if ref_element.dim() != 2:
        return None

    # Vectorized decoding: (n_heavy,) -> atomic numbers
    atomic_numbers = ref_element[:n_heavy].argmax(dim=-1)  # (n_heavy,)

    # Convert to Python list
    return atomic_numbers.cpu().tolist()

# ========================================
# Coordinate Preprocessing Functions
# Migrated from base.py for reusability
# ========================================

def normalize_coords(
    coords: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Normalize coordinate tensor to (batch, n_atoms, 3) shape.

    This function handles both batched and unbatched coordinate inputs,
    ensuring consistent (batch, n_atoms, 3) output format for potential
    calculations.

    Args:
        coords: Input coordinates, either:
            - (N_atom, 3): Unbatched coordinates
            - (B, N_atom, 3): Batched coordinates (B=ensemble dimension)

    Returns:
        tuple containing:
            - coords: Normalized to (batch, n_atoms, 3)
            - had_batch_dim: True if input already had batch dimension

    Raises:
        ValueError: If coords is not 2D or 3D tensor

    Examples:
        >>> coords_2d = torch.randn(100, 3)
        >>> coords_norm, had_batch = normalize_coords(coords_2d)
        >>> coords_norm.shape
        torch.Size([1, 100, 3])
        >>> had_batch
        False
    """
    if coords.dim() == 2: # (N_atom, 3) -> (1, N_atom, 3)
        return coords.unsqueeze(0), False
    elif coords.dim() == 3: # (B, N_atom, 3) - already correct
        return coords, True
    else:
        raise ValueError(
            f"coords must be 2D or 3D tensor, got {coords.dim()}D: {tuple(coords.shape)}"
        )


def extract_hydrogen_coords(
    mol_with_h: Chem.Mol,
    n_heavy: int,
    device: torch.device,
) -> torch.Tensor:
    """Extract hydrogen coordinates from RDKit molecule.

    This function extracts 3D coordinates of hydrogen atoms from an RDKit molecule
    and converts them to a PyTorch tensor. Hydrogens are assumed to be indexed
    after heavy atoms (indices >= n_heavy).

    Args:
        mol_with_h: RDKit Mol object with hydrogens added
        n_heavy: Number of heavy atoms (hydrogens start at index n_heavy)
        device: Target device for the output tensor (CPU or GPU)

    Returns:
        Hydrogen coordinates tensor of shape (n_hydrogens, 3)

    Raises:
        ValueError: If molecule has no hydrogens or no hydrogen atoms found

    Example:
        >>> mol_with_h = Chem.AddHs(mol)
        >>> h_coords = extract_hydrogen_coords(mol_with_h, n_heavy=10, device='cuda')
        >>> h_coords.shape
        torch.Size([15, 3])  # 15 hydrogens with 3D coordinates
    """
    n_total = mol_with_h.GetNumAtoms()

    if n_total <= n_heavy:
        raise ValueError(
            f"Molecule has no hydrogens: n_total={n_total}, n_heavy={n_heavy}"
        )

    # Extract hydrogen coordinates (atoms after n_heavy index)
    conf = mol_with_h.GetConformer(0)
    h_coords = []

    for atom_idx in range(n_heavy, n_total):
        atom = mol_with_h.GetAtomWithIdx(atom_idx)
        if atom.GetAtomicNum() == 1:  # Hydrogen
            pos = conf.GetAtomPosition(atom_idx)
            h_coords.append([pos.x, pos.y, pos.z])

    if not h_coords:
        raise ValueError("No hydrogen atoms found in molecule")

    h_coords_tensor = torch.tensor(h_coords, dtype=torch.float32, device=device)

    return h_coords_tensor

