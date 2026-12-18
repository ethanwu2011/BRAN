"""MappingProxyType adapter for the fixed D42 identity capture (D48, version 2).

Only the outer context container is copied. The D42 identity, dtype, value,
retinal-byte and run-record checks are unchanged. Call only inside the same
locked runner with output suppression as D42.
"""

from types import MappingProxyType

import bran_fixed_frame_order_d42 as d42


ERROR = d42.ERROR
PrivateFrameOrder = d42.PrivateFrameOrder
private_equal = d42.private_equal


def _capture(bound, source_binding, canonical_ids, original_folds,
             *, endpoint_names, align, native_source):
    """Adapt the source context type, then delegate every check to D42."""
    def aligned_with_dict_context(paired, source, names, context):
        result = align(paired, source, names, context)
        if type(result) is not tuple or len(result) != 11:
            raise ValueError(ERROR) from None
        source_context = result[0]
        if type(source_context) is MappingProxyType:
            source_context = dict(source_context)
        elif type(source_context) is not dict:
            raise ValueError(ERROR) from None
        return (source_context, *result[1:])

    return d42._capture(
        bound, source_binding, canonical_ids, original_folds,
        endpoint_names=endpoint_names, align=aligned_with_dict_context,
        native_source=native_source,
    )


def capture(bound, source_binding, canonical_ids, original_folds):
    """Reload the original source with its verified reference functions."""
    import bran_multisource_reference_predictions_v2 as references
    import bran_multisource_reference_roles_v2 as roles

    return _capture(
        bound, source_binding, canonical_ids, original_folds,
        endpoint_names=references._endpoint_names,
        align=references._align,
        native_source=roles.old.origin.native.source,
    )
