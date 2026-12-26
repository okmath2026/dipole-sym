"""Short-chain spectrum for the uniformly gauged angular-dipole sl(2) chain.

The calculation uses the one-loop harmonic action in a fixed total-derivative
sector and projects onto states invariant under ordinary cyclic translation.
The latter is the physical sector after shifting every magnon momentum by the
angular-dipole parameter. Optional checks cover the half-twist response and the
exact boundary quantization produced by a local two-derivative contact term.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np


def compositions(total: int, length: int):
    if length == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, length - 1):
            yield (first,) + rest


def harmonic(n: int) -> float:
    return sum(1.0 / k for k in range(1, n + 1))


def rotate(state: tuple[int, ...], steps: int = 1) -> tuple[int, ...]:
    steps %= len(state)
    return state[steps:] + state[:steps]


def translation_orbits(basis: list[tuple[int, ...]]):
    remaining = set(basis)
    orbits = []
    while remaining:
        seed = min(remaining)
        orbit = []
        current = seed
        while current not in orbit:
            orbit.append(current)
            current = rotate(current)
        orbit = sorted(set(orbit))
        orbits.append(orbit)
        remaining.difference_update(orbit)
    return sorted(orbits, key=lambda orbit: orbit[0])


def full_hamiltonian(length: int, derivatives: int, theta: float):
    basis = list(compositions(derivatives, length))
    index = {state: i for i, state in enumerate(basis)}
    matrix = np.zeros((len(basis), len(basis)), dtype=np.complex128)

    for source_index, source in enumerate(basis):
        for site in range(length):
            neighbor = (site + 1) % length
            left = source[site]
            right = source[neighbor]
            matrix[source_index, source_index] += harmonic(left) + harmonic(right)

            for moved in range(1, left + 1):
                target = list(source)
                target[site] -= moved
                target[neighbor] += moved
                matrix[index[tuple(target)], source_index] += (
                    -np.exp(1j * theta * moved) / moved
                )

            for moved in range(1, right + 1):
                target = list(source)
                target[site] += moved
                target[neighbor] -= moved
                matrix[index[tuple(target)], source_index] += (
                    -np.exp(-1j * theta * moved) / moved
                )

    return basis, matrix


def cyclic_projection(basis: list[tuple[int, ...]]):
    orbits = translation_orbits(basis)
    projector = np.zeros((len(basis), len(orbits)), dtype=np.complex128)
    index = {state: i for i, state in enumerate(basis)}
    for column, orbit in enumerate(orbits):
        normalization = math.sqrt(len(orbit))
        for state in orbit:
            projector[index[state], column] = 1.0 / normalization
    return orbits, projector


def physical_spectrum(length: int, derivatives: int, theta: float):
    basis, full = full_hamiltonian(length, derivatives, theta)
    orbits, projector = cyclic_projection(basis)
    reduced = projector.conj().T @ full @ projector
    hermiticity_error = np.max(np.abs(reduced - reduced.conj().T))
    commutator_proxy = np.max(np.abs(full @ (projector @ projector.conj().T)
                                         - (projector @ projector.conj().T) @ full))
    eigenvalues = np.linalg.eigvalsh(reduced)
    return {
        "basis_dimension": len(basis),
        "physical_dimension": len(orbits),
        "hermiticity_error": float(hermiticity_error),
        "projection_commutator_error": float(commutator_proxy),
        "eigenvalues": np.real_if_close(eigenvalues).real,
    }


def cyclic_matrix(length: int, derivatives: int, theta: float):
    """Return the cyclically projected one-loop matrix."""
    basis, full = full_hamiltonian(length, derivatives, theta)
    _, projector = cyclic_projection(basis)
    return np.real_if_close(projector.conj().T @ full @ projector).real


def relative_two_derivative_matrix(
    length: int, theta: float, contact_strength: float = 0.0
):
    """Exact M=2 relative-separation matrix, including g|A><A|."""
    if length < 2:
        raise ValueError("the relative two-derivative basis requires L >= 2")
    cosine = math.cos(theta)
    dimension = length // 2 + 1
    matrix = 4.0 * np.eye(dimension)
    matrix[0, 0] = 4.0 - 2.0 * cosine ** 2 + contact_strength

    if length == 2:
        matrix[0, 1] = matrix[1, 0] = -2.0 * math.sqrt(2.0) * cosine
        return matrix

    for separation in range(dimension - 1):
        hopping = -2.0 * cosine
        if length % 2 == 0 and separation == dimension - 2:
            hopping *= math.sqrt(2.0)
        matrix[separation, separation + 1] = hopping
        matrix[separation + 1, separation] = hopping

    if length % 2:
        matrix[-1, -1] = 4.0 - 2.0 * cosine
    return matrix


def universal_tangent_slopes(length: int):
    """Analytic slopes at theta=pi/2 for the cyclic M=2 sector."""
    return np.sort(
        [4.0 * math.cos((2 * j - 1) * math.pi / (length + 2))
         for j in range(1, length // 2 + 2)]
    )


def universal_contact_curvatures(length: int):
    """Quadratic energy coefficients fixed by the contact-state probability."""
    q_values = np.array(
        [(2 * j - 1) * math.pi / (length + 2)
         for j in range(1, length // 2 + 2)]
    )
    slopes = 4.0 * np.cos(q_values)
    curvatures = -8.0 * np.sin(q_values) ** 2 / (length + 2)
    return curvatures[np.argsort(slopes)]


def analytic_two_derivative_trace(length: int, theta: float):
    """Exact trace sum rule for the cyclic M=2 spectrum."""
    physical_dimension = length // 2 + 1
    cosine = math.cos(theta)
    parity_endpoint = 2.0 * cosine if length % 2 else 0.0
    return 4.0 * physical_dimension - 2.0 * cosine ** 2 - parity_endpoint


def unified_quantization_residual(length: int, theta: float):
    """Maximum residual of the parity-independent scattering equation."""
    cosine = math.cos(theta)
    if abs(cosine) < 1.0e-12:
        return 0.0
    energies = np.linalg.eigvalsh(cyclic_matrix(length, 2, theta))
    momenta = np.arccos(np.clip((4.0 - energies) / (4.0 * cosine), -1.0, 1.0))
    residuals = np.cos((length + 2) * momenta / 2.0)
    residuals -= cosine * np.cos(length * momenta / 2.0)
    return float(np.max(np.abs(residuals)))


def contact_quantization_residual(
    length: int, theta: float, contact_strength: float
):
    """Residual for scattering levels with a local coincident-site coupling."""
    cosine = math.cos(theta)
    if abs(cosine) < 1.0e-12:
        return 0.0
    boundary_parameter = cosine - contact_strength / (2.0 * cosine)
    energies = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, theta, contact_strength)
    )
    cosine_momenta = (4.0 - energies) / (4.0 * cosine)
    scattering = np.abs(cosine_momenta) <= 1.0 + 1.0e-11
    momenta = np.arccos(np.clip(cosine_momenta[scattering], -1.0, 1.0))
    residuals = np.cos((length + 2) * momenta / 2.0)
    residuals -= boundary_parameter * np.cos(length * momenta / 2.0)
    return float(np.max(np.abs(residuals))) if residuals.size else 0.0


def half_twist_contact_error(length: int, contact_strength: float):
    """Check the exact rank-one contact spectrum at theta=pi/2."""
    numerical = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, math.pi / 2, contact_strength)
    )
    expected = np.sort(
        np.array([4.0] * (length // 2) + [4.0 + contact_strength])
    )
    return float(np.max(np.abs(numerical - expected)))


def double_scaling_limit_matrix(length: int, kappa_contact: float):
    """Limit of (H-4 I)/(2 cos(theta)) for g=2 cos(theta) kappa."""
    dimension = length // 2 + 1
    matrix = np.zeros((dimension, dimension))
    matrix[0, 0] = kappa_contact
    for separation in range(dimension - 1):
        hopping = -1.0
        if length % 2 == 0 and separation == dimension - 2:
            hopping *= math.sqrt(2.0)
        matrix[separation, separation + 1] = hopping
        matrix[separation + 1, separation] = hopping
    if length % 2:
        matrix[-1, -1] = -1.0
    return matrix


def double_scaling_error(
    length: int, kappa_contact: float, cosine: float = 1.0e-6
):
    """Finite-c error against the universal half-twist crossover matrix."""
    if not 0.0 < cosine < 1.0:
        raise ValueError("the scaling check requires 0 < cos(theta) < 1")
    theta = math.acos(cosine)
    contact_strength = 2.0 * cosine * kappa_contact
    finite = relative_two_derivative_matrix(length, theta, contact_strength)
    scaled = (finite - 4.0 * np.eye(finite.shape[0])) / (2.0 * cosine)
    limiting = double_scaling_limit_matrix(length, kappa_contact)
    return float(
        np.max(np.abs(np.linalg.eigvalsh(scaled) - np.linalg.eigvalsh(limiting)))
    )


def contact_spectral_flow_errors(
    length: int, theta: float, contact_strength: float, step: float = 1.0e-5
):
    """Check dE_j/dg=|<A|psi_j>|^2 and its unit sum rule."""
    matrix = relative_two_derivative_matrix(length, theta, contact_strength)
    _, eigenvectors = np.linalg.eigh(matrix)
    plus = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, theta, contact_strength + step)
    )
    minus = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, theta, contact_strength - step)
    )
    finite_difference = (plus - minus) / (2.0 * step)
    contact_weights = eigenvectors[0, :] ** 2
    return (
        float(np.max(np.abs(finite_difference - contact_weights))),
        float(abs(np.sum(finite_difference) - 1.0)),
    )


def contact_interlacing_error(
    length: int, theta: float, lower_strength: float, upper_strength: float
):
    """Maximum violation of rank-one interlacing for g_upper > g_lower."""
    if not upper_strength > lower_strength:
        raise ValueError("interlacing requires upper_strength > lower_strength")
    lower = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, theta, lower_strength)
    )
    upper = np.linalg.eigvalsh(
        relative_two_derivative_matrix(length, theta, upper_strength)
    )
    violations = [np.max(lower - upper)]
    if lower.size > 1:
        violations.append(np.max(upper[:-1] - lower[1:]))
    return float(max(0.0, *violations))


def threshold_scaling_prediction(scaling_variable: float):
    """Universal energy and contact weight at the attractive threshold.

    The scaled energy is (L+1)^2 (E-E_th)/(2 cos(theta)); the scaled
    contact weight is (L+1)|<A|psi>|^2.  Positive scaling variable gives
    a scattering level and negative scaling variable gives a bound level.
    """
    if abs(scaling_variable) < 1.0e-14:
        return 0.0, 2.0

    if scaling_variable > 0.0:
        lower = 0.0
        upper = math.pi * (1.0 - 1.0e-14)
        for _ in range(100):
            momentum = 0.5 * (lower + upper)
            value = momentum * math.tan(momentum / 2.0)
            if value < scaling_variable:
                lower = momentum
            else:
                upper = momentum
        momentum = 0.5 * (lower + upper)
        denominator = math.tan(momentum / 2.0)
        denominator += 0.5 * momentum / math.cos(momentum / 2.0) ** 2
        return momentum ** 2, 2.0 * momentum / denominator

    target = -scaling_variable
    lower = 0.0
    upper = max(2.0, target + 2.0)
    while upper * math.tanh(upper / 2.0) < target:
        upper *= 2.0
    for _ in range(100):
        inverse_length = 0.5 * (lower + upper)
        value = inverse_length * math.tanh(inverse_length / 2.0)
        if value < target:
            lower = inverse_length
        else:
            upper = inverse_length
    inverse_length = 0.5 * (lower + upper)
    denominator = math.tanh(inverse_length / 2.0)
    denominator += (
        0.5 * inverse_length / math.cosh(inverse_length / 2.0) ** 2
    )
    return -inverse_length ** 2, 2.0 * inverse_length / denominator


def finite_threshold_scaling(
    length: int, cosine: float, scaling_variable: float
):
    """Finite-chain observables in the attractive-threshold scaling window."""
    if not 0.0 < cosine < 1.0:
        raise ValueError("the threshold check requires 0 < cos(theta) < 1")
    effective_length = length + 1.0
    boundary_ratio = scaling_variable / (2.0 * effective_length)
    if abs(1.0 + boundary_ratio) < 1.0e-12:
        raise ValueError("the requested scaling point makes a_g singular")
    boundary_parameter = (1.0 - boundary_ratio) / (1.0 + boundary_ratio)
    contact_strength = 2.0 * cosine * (cosine - boundary_parameter)
    matrix = relative_two_derivative_matrix(
        length, math.acos(cosine), contact_strength
    )
    energies, eigenvectors = np.linalg.eigh(matrix)
    threshold = 4.0 - 4.0 * cosine
    scaled_energy = effective_length ** 2 * (energies[0] - threshold)
    scaled_energy /= 2.0 * cosine
    scaled_contact = effective_length * eigenvectors[0, 0] ** 2
    scaled_response = (
        scaled_contact * (1.0 + boundary_parameter) ** 2 / 4.0
    )
    return (
        float(scaled_energy),
        float(scaled_contact),
        float(scaled_response),
        float(contact_strength),
        float(boundary_parameter),
    )


def semi_infinite_contact_resolvent(
    spectral_parameter: complex, cosine: float, boundary_parameter: float
):
    """Retarded coincident-site resolvent of the semi-infinite relative chain."""
    if not 0.0 < cosine < 1.0:
        raise ValueError("the resolvent formula requires 0 < cos(theta) < 1")
    root = np.sqrt(
        complex((spectral_parameter - 4.0) ** 2 - 16.0 * cosine ** 2)
    )
    if root.imag < 0.0:
        root = -root
    denominator = spectral_parameter - 4.0 + 4.0 * cosine * boundary_parameter
    return 2.0 / (denominator + root)


def continuum_contact_weight(boundary_parameter: float, order: int = 800):
    """Integrated continuum weight in the coincident-site spectral measure."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    momenta = 0.5 * math.pi * (nodes + 1.0)
    quadrature_weights = 0.5 * math.pi * weights
    denominator = (
        1.0
        + boundary_parameter ** 2
        - 2.0 * boundary_parameter * np.cos(momenta)
    )
    integrand = 2.0 * np.sin(momenta) ** 2 / (math.pi * denominator)
    return float(np.sum(quadrature_weights * integrand))


def contact_resolvent_rows(
    length: int,
    cosine: float,
    boundary_parameters: list[float],
    broadening: float,
):
    """Compare the finite-chain contact resolvent with its infinite limit."""
    if broadening <= 0.0:
        raise ValueError("the resolvent broadening must be positive")
    energies = np.linspace(4.0 - 4.0 * cosine + 0.15, 4.0 + 4.0 * cosine - 0.15, 19)
    rows = []
    theta = math.acos(cosine)
    for boundary_parameter in boundary_parameters:
        contact_strength = 2.0 * cosine * (cosine - boundary_parameter)
        matrix = relative_two_derivative_matrix(
            length, theta, contact_strength
        )
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        contact_weights = eigenvectors[0, :] ** 2
        continuum_weight = continuum_contact_weight(boundary_parameter)
        expected_continuum_weight = (
            1.0
            if abs(boundary_parameter) <= 1.0
            else boundary_parameter ** -2
        )
        bound_weight = (
            1.0 - boundary_parameter ** -2
            if abs(boundary_parameter) > 1.0
            else 0.0
        )
        for energy in energies:
            spectral_parameter = complex(energy, broadening)
            finite_resolvent = np.sum(
                contact_weights / (spectral_parameter - eigenvalues)
            )
            analytic_resolvent = semi_infinite_contact_resolvent(
                spectral_parameter, cosine, boundary_parameter
            )
            rows.append(
                {
                    "L": length,
                    "cosine": f"{cosine:.15g}",
                    "a_g": f"{boundary_parameter:.15g}",
                    "g": f"{contact_strength:.15g}",
                    "energy": f"{energy:.15g}",
                    "broadening": f"{broadening:.15g}",
                    "finite_resolvent_real": f"{finite_resolvent.real:.15g}",
                    "finite_resolvent_imag": f"{finite_resolvent.imag:.15g}",
                    "analytic_resolvent_real": f"{analytic_resolvent.real:.15g}",
                    "analytic_resolvent_imag": f"{analytic_resolvent.imag:.15g}",
                    "resolvent_error": f"{abs(finite_resolvent - analytic_resolvent):.15g}",
                    "continuum_weight": f"{continuum_weight:.15g}",
                    "expected_continuum_weight": f"{expected_continuum_weight:.15g}",
                    "bound_weight": f"{bound_weight:.15g}",
                    "total_weight": f"{continuum_weight + bound_weight:.15g}",
                }
            )
    return rows


def even_twist_reflection_error(length: int, theta: float):
    """Check Spec(theta)=Spec(pi-theta) for even lengths."""
    if length % 2:
        return 0.0
    first = np.linalg.eigvalsh(cyclic_matrix(length, 2, theta))
    reflected = np.linalg.eigvalsh(cyclic_matrix(length, 2, math.pi - theta))
    return float(np.max(np.abs(first - reflected)))


def tangent_response_errors(length: int, epsilon: float = 1.0e-4):
    """Check both linear slopes and quadratic contact coefficients."""
    half_twist = math.pi / 2
    h0 = cyclic_matrix(length, 2, half_twist)
    hp = cyclic_matrix(length, 2, half_twist + epsilon)
    hm = cyclic_matrix(length, 2, half_twist - epsilon)
    tangent = (hp - hm) / (2.0 * epsilon)
    contact = (hp + hm - 2.0 * h0) / (2.0 * epsilon ** 2)
    numerical_slopes, eigenvectors = np.linalg.eigh(tangent)
    numerical_curvatures = np.real(np.diag(eigenvectors.T @ contact @ eigenvectors))
    slope_error = np.max(
        np.abs(numerical_slopes - universal_tangent_slopes(length))
    )
    curvature_error = np.max(
        np.abs(numerical_curvatures - universal_contact_curvatures(length))
    )
    return float(slope_error), float(curvature_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--thetas",
        type=float,
        nargs="*",
        default=[0.0, math.pi / 6, math.pi / 3, math.pi / 2],
    )
    parser.add_argument("--lengths", type=int, nargs="*", default=[2, 3, 4])
    parser.add_argument("--derivatives", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument(
        "--check-tangent-slopes",
        action="store_true",
        help="verify the analytic half-twist slopes for all requested lengths",
    )
    parser.add_argument(
        "--check-contact-coupling",
        action="store_true",
        help="verify contact-modified quantization and half-twist rank-one splitting",
    )
    parser.add_argument(
        "--contact-strengths",
        type=float,
        nargs="*",
        default=[0.3, -0.7, 2.0],
    )
    parser.add_argument(
        "--contact-output",
        type=Path,
        help="optional CSV file for spectra with the requested contact strengths",
    )
    parser.add_argument(
        "--check-double-scaling",
        action="store_true",
        help="verify the universal crossover as g=2 cos(theta) kappa",
    )
    parser.add_argument(
        "--double-scaling-lambdas",
        type=float,
        nargs="*",
        default=[-2.0, -1.2, -0.5, 0.0, 0.7, 1.3, 2.0],
    )
    parser.add_argument(
        "--scaling-output",
        type=Path,
        help="optional CSV file for double-scaling convergence errors",
    )
    parser.add_argument(
        "--check-contact-flow",
        action="store_true",
        help="verify contact spectral flow and its unit sum rule",
    )
    parser.add_argument(
        "--flow-strengths",
        type=float,
        nargs="*",
        default=[-0.7, 0.3, 2.0],
    )
    parser.add_argument(
        "--flow-output",
        type=Path,
        help="optional CSV file for contact-flow and interlacing errors",
    )
    parser.add_argument(
        "--check-threshold-scaling",
        action="store_true",
        help="verify the universal finite-size crossover at the attractive threshold",
    )
    parser.add_argument(
        "--threshold-sigmas",
        type=float,
        nargs="*",
        default=[-8.0, -3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0, 8.0],
    )
    parser.add_argument(
        "--threshold-cosine",
        type=float,
        default=0.63,
    )
    parser.add_argument(
        "--threshold-output",
        type=Path,
        help="optional CSV file for threshold-crossover observables",
    )
    parser.add_argument(
        "--check-contact-resolvent",
        action="store_true",
        help="verify the contact resolvent and its spectral-weight sum rule",
    )
    parser.add_argument(
        "--resolvent-boundary-parameters",
        type=float,
        nargs="*",
        default=[-1.5, -1.0, -0.4, 0.4, 1.0, 1.5],
    )
    parser.add_argument(
        "--resolvent-cosine",
        type=float,
        default=0.63,
    )
    parser.add_argument(
        "--resolvent-broadening",
        type=float,
        default=0.12,
    )
    parser.add_argument(
        "--resolvent-output",
        type=Path,
        help="optional CSV file for contact-resolvent checks",
    )
    args = parser.parse_args()

    rows = []
    max_hermiticity = 0.0
    max_projection_error = 0.0
    for length, derivatives, theta in itertools.product(
        args.lengths, args.derivatives, args.thetas
    ):
        result = physical_spectrum(length, derivatives, theta)
        max_hermiticity = max(max_hermiticity, result["hermiticity_error"])
        max_projection_error = max(
            max_projection_error, result["projection_commutator_error"]
        )
        for level, energy in enumerate(result["eigenvalues"]):
            rows.append(
                {
                    "L": length,
                    "M": derivatives,
                    "theta": f"{theta:.15g}",
                    "theta_over_pi": f"{theta / math.pi:.15g}",
                    "full_dimension": result["basis_dimension"],
                    "physical_dimension": result["physical_dimension"],
                    "level": level,
                    "energy": f"{energy:.15g}",
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} levels to {args.output}")
    print(f"max Hermiticity error: {max_hermiticity:.3e}")
    print(f"max [H,P_cyclic] proxy: {max_projection_error:.3e}")
    if args.check_tangent_slopes:
        response_errors = [tangent_response_errors(length) for length in args.lengths]
        max_slope_error = max(error[0] for error in response_errors)
        max_curvature_error = max(error[1] for error in response_errors)
        trace_errors = [
            abs(
                np.trace(cyclic_matrix(length, 2, theta))
                - analytic_two_derivative_trace(length, theta)
            )
            for length in args.lengths
            for theta in args.thetas
        ]
        quantization_errors = [
            unified_quantization_residual(length, theta)
            for length in args.lengths
            for theta in args.thetas
        ]
        reflection_errors = [
            even_twist_reflection_error(length, theta)
            for length in args.lengths
            for theta in args.thetas
        ]
        print(f"max half-twist slope error: {max_slope_error:.3e}")
        print(f"max half-twist curvature error: {max_curvature_error:.3e}")
        print(f"max two-derivative trace-rule error: {max(trace_errors):.3e}")
        print(f"max unified quantization residual: {max(quantization_errors):.3e}")
        print(f"max even-length twist-reflection error: {max(reflection_errors):.3e}")
    if args.check_contact_coupling:
        contact_errors = [
            contact_quantization_residual(length, theta, strength)
            for length in args.lengths
            for theta in args.thetas
            if abs(math.cos(theta)) > 1.0e-12
            for strength in args.contact_strengths
        ]
        half_twist_errors = [
            half_twist_contact_error(length, strength)
            for length in args.lengths
            for strength in args.contact_strengths
        ]
        print(f"max contact quantization residual: {max(contact_errors):.3e}")
        print(f"max half-twist contact-spectrum error: {max(half_twist_errors):.3e}")
        if args.contact_output is not None:
            contact_rows = []
            for length, theta, strength in itertools.product(
                args.lengths, args.thetas, args.contact_strengths
            ):
                cosine = math.cos(theta)
                energies = np.linalg.eigvalsh(
                    relative_two_derivative_matrix(length, theta, strength)
                )
                band_low = 4.0 - 4.0 * abs(cosine)
                band_high = 4.0 + 4.0 * abs(cosine)
                if abs(cosine) > 1.0e-12:
                    boundary_parameter = cosine - strength / (2.0 * cosine)
                    predicted_bound = abs(boundary_parameter) > 1.0
                    predicted_energy = (
                        4.0
                        - 2.0
                        * cosine
                        * (boundary_parameter + 1.0 / boundary_parameter)
                        if predicted_bound
                        else math.nan
                    )
                else:
                    boundary_parameter = math.nan
                    predicted_bound = strength != 0.0
                    predicted_energy = 4.0 + strength if predicted_bound else math.nan
                for level, energy in enumerate(energies):
                    if energy < band_low - 1.0e-10:
                        level_type = "below-band"
                    elif energy > band_high + 1.0e-10:
                        level_type = "above-band"
                    else:
                        level_type = "scattering"
                    contact_rows.append(
                        {
                            "L": length,
                            "theta": f"{theta:.15g}",
                            "g": f"{strength:.15g}",
                            "a_g": f"{boundary_parameter:.15g}",
                            "level": level,
                            "energy": f"{energy:.15g}",
                            "level_type": level_type,
                            "predicted_bound_state": predicted_bound,
                            "predicted_infinite_L_energy": f"{predicted_energy:.15g}",
                        }
                    )
            args.contact_output.parent.mkdir(parents=True, exist_ok=True)
            with args.contact_output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(contact_rows[0]))
                writer.writeheader()
                writer.writerows(contact_rows)
            print(f"wrote {len(contact_rows)} contact levels to {args.contact_output}")
    if args.check_double_scaling:
        scaling_rows = [
            {
                "L": length,
                "kappa": f"{kappa_contact:.15g}",
                "cosine": "1e-6",
                "max_eigenvalue_error": f"{double_scaling_error(length, kappa_contact):.15g}",
            }
            for length in args.lengths
            for kappa_contact in args.double_scaling_lambdas
        ]
        scaling_errors = [float(row["max_eigenvalue_error"]) for row in scaling_rows]
        print(f"max double-scaling eigenvalue error: {max(scaling_errors):.3e}")
        if args.scaling_output is not None:
            args.scaling_output.parent.mkdir(parents=True, exist_ok=True)
            with args.scaling_output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(scaling_rows[0]))
                writer.writeheader()
                writer.writerows(scaling_rows)
            print(f"wrote {len(scaling_rows)} scaling checks to {args.scaling_output}")
    if args.check_contact_flow:
        flow_rows = [
            {
                "L": length,
                "theta": f"{theta:.15g}",
                "g": f"{strength:.15g}",
                "hellmann_feynman_error": f"{errors[0]:.15g}",
                "sum_rule_error": f"{errors[1]:.15g}",
            }
            for length in args.lengths
            for theta in args.thetas
            for strength in args.flow_strengths
            for errors in [contact_spectral_flow_errors(length, theta, strength)]
        ]
        flow_errors = [
            (float(row["hellmann_feynman_error"]), float(row["sum_rule_error"]))
            for row in flow_rows
        ]
        sorted_strengths = sorted(set(args.flow_strengths))
        interlacing_errors = [
            contact_interlacing_error(length, theta, lower, upper)
            for length in args.lengths
            for theta in args.thetas
            for lower, upper in zip(sorted_strengths[:-1], sorted_strengths[1:])
        ]
        print(
            "max contact-flow Hellmann-Feynman error: "
            f"{max(error[0] for error in flow_errors):.3e}"
        )
        print(
            "max contact-flow sum-rule error: "
            f"{max(error[1] for error in flow_errors):.3e}"
        )
        print(f"max contact interlacing violation: {max(interlacing_errors):.3e}")
        if args.flow_output is not None:
            args.flow_output.parent.mkdir(parents=True, exist_ok=True)
            with args.flow_output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(flow_rows[0]))
                writer.writeheader()
                writer.writerows(flow_rows)
            print(f"wrote {len(flow_rows)} contact-flow checks to {args.flow_output}")
    if args.check_threshold_scaling:
        threshold_rows = []
        for length, scaling_variable in itertools.product(
            args.lengths, args.threshold_sigmas
        ):
            effective_length = length + 1.0
            boundary_ratio = scaling_variable / (2.0 * effective_length)
            if abs(1.0 + boundary_ratio) < 1.0e-12:
                # This coordinate sends a_g to infinity and is not part of the
                # finite Robin scaling chart.
                continue
            predicted_energy, predicted_contact = threshold_scaling_prediction(
                scaling_variable
            )
            (
                finite_energy,
                finite_contact,
                finite_response,
                strength,
                boundary_parameter,
            ) = finite_threshold_scaling(
                length, args.threshold_cosine, scaling_variable
            )
            threshold_rows.append(
                {
                    "L": length,
                    "cosine": f"{args.threshold_cosine:.15g}",
                    "sigma": f"{scaling_variable:.15g}",
                    "g": f"{strength:.15g}",
                    "a_g": f"{boundary_parameter:.15g}",
                    "scaled_energy": f"{finite_energy:.15g}",
                    "predicted_scaled_energy": f"{predicted_energy:.15g}",
                    "energy_error": f"{abs(finite_energy - predicted_energy):.15g}",
                    "scaled_contact": f"{finite_contact:.15g}",
                    "scaled_response": f"{finite_response:.15g}",
                    "predicted_scaled_response": f"{predicted_contact:.15g}",
                    "response_error": f"{abs(finite_response - predicted_contact):.15g}",
                }
            )
        print(
            "max attractive-threshold scaled-energy error: "
            f"{max(float(row['energy_error']) for row in threshold_rows):.3e}"
        )
        print(
            "max attractive-threshold scaled-response error: "
            f"{max(float(row['response_error']) for row in threshold_rows):.3e}"
        )
        if args.threshold_output is not None:
            args.threshold_output.parent.mkdir(parents=True, exist_ok=True)
            with args.threshold_output.open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(threshold_rows[0])
                )
                writer.writeheader()
                writer.writerows(threshold_rows)
            print(
                f"wrote {len(threshold_rows)} threshold checks "
                f"to {args.threshold_output}"
            )
    if args.check_contact_resolvent:
        resolvent_rows = []
        for length in args.lengths:
            resolvent_rows.extend(
                contact_resolvent_rows(
                    length,
                    args.resolvent_cosine,
                    args.resolvent_boundary_parameters,
                    args.resolvent_broadening,
                )
            )
        max_resolvent_error = max(
            float(row["resolvent_error"]) for row in resolvent_rows
        )
        max_continuum_weight_error = max(
            abs(
                float(row["continuum_weight"])
                - float(row["expected_continuum_weight"])
            )
            for row in resolvent_rows
        )
        max_total_weight_error = max(
            abs(float(row["total_weight"]) - 1.0) for row in resolvent_rows
        )
        print(f"max contact-resolvent error: {max_resolvent_error:.3e}")
        print(
            "max continuum spectral-weight error: "
            f"{max_continuum_weight_error:.3e}"
        )
        print(
            "max total contact spectral-weight error: "
            f"{max_total_weight_error:.3e}"
        )
        if args.resolvent_output is not None:
            args.resolvent_output.parent.mkdir(parents=True, exist_ok=True)
            with args.resolvent_output.open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(resolvent_rows[0])
                )
                writer.writeheader()
                writer.writerows(resolvent_rows)
            print(
                f"wrote {len(resolvent_rows)} contact-resolvent checks "
                f"to {args.resolvent_output}"
            )


if __name__ == "__main__":
    main()
