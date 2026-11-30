import unittest
from harpq.k_wire import validate_input
from harpq.anchor_wire import encode_request


class WireRequestTests(unittest.TestCase):
    def test_own_request_cannot_supply_reference_continuation(self):
        row=list(range(9,74))
        req=encode_request(row,8,"own").encode()
        validate_input(req,row,"own")
        with self.assertRaises(ValueError):validate_input(req+b" 32",row,"own")

    def test_common_request_rejects_another_prompt_or_shifted_target(self):
        row=list(range(10,75))
        req=encode_request(row,8,"common").encode()
        validate_input(req,row,"common")
        with self.assertRaises(ValueError):validate_input(req,list(range(11,76)),"common")
