import tenseal as ts


def create_context():

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )

    context.generate_galois_keys()

    context.global_scale = 2 ** 40

    return context


def encrypt_segments(context, segments):
    """
    Encrypt gradient segments
    """

    encrypted_segments = []

    for seg in segments:
        enc = ts.ckks_vector(context, seg.detach().cpu().numpy())
        encrypted_segments.append(enc)

    return encrypted_segments


def decrypt_segments(enc_segments):
    """
    Decrypt encrypted gradient segments
    """

    decrypted = []

    for seg in enc_segments:
        decrypted.extend(seg.decrypt())

    return decrypted