# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.te.graph_utils import (
    NEMO_ALL_DIGIT,
    NEMO_ALL_ZERO,
    GraphFst,
    insert_space,
)
from nemo_text_processing.text_normalization.te.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.te.utils import get_abs_path, load_labels

suffix_union = pynini.union(*(row[0] for row in load_labels(get_abs_path("data/date/suffixes.tsv")) if row))
prefix_union = pynini.union(*(row[0] for row in load_labels(get_abs_path("data/date/prefixes.tsv")) if row))
century_word_union = pynini.union(*(row[0] for row in load_labels(get_abs_path("data/date/century_words.tsv")) if row))


class DateFst(GraphFst):
    """
    Finite state transducer for classifying Telugu dates, e.g.
        "25-03-2020" -> date { day: "ఇరవై ఐదు" month: "మార్చి" year: "రెండు వేల ఇరవై" }
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="date", kind="classify", deterministic=deterministic)

        ordinal = OrdinalFst(cardinal=cardinal, deterministic=deterministic)

        months = pynini.string_file(get_abs_path("data/date/months.tsv"))
        era_tokens = pynini.string_file(get_abs_path("data/date/era_tokens.tsv"))
        range_sep = pynini.string_file(get_abs_path("data/date/range_separator.tsv"))

        strip_leading_zero = pynini.closure(pynutil.delete(NEMO_ALL_ZERO), 0, 1) + cardinal.final_graph
        days = pynini.compose(pynini.closure(NEMO_ALL_DIGIT, 1, 2), strip_leading_zero).optimize()

        graph_year = pynini.compose(pynini.closure(NEMO_ALL_DIGIT, 1, 4), cardinal.final_graph)
        graph_year_four = pynini.compose(NEMO_ALL_DIGIT**4, cardinal.final_graph)
        graph_year_two = pynini.compose(NEMO_ALL_DIGIT**2, cardinal.final_graph)
        graph_year_three_plus = pynini.compose(pynini.closure(NEMO_ALL_DIGIT, 3, 4), cardinal.final_graph)

        delete_dash = pynutil.delete("-")
        delete_slash = pynutil.delete("/")
        delete_dot = pynutil.delete(".")
        delete_separator = pynini.union(delete_dash, delete_slash, delete_dot)

        days_graph = pynutil.insert("day: \"") + days + pynutil.insert("\"") + insert_space
        months_graph = pynutil.insert("month: \"") + months + pynutil.insert("\"") + insert_space
        years_graph = pynutil.insert("year: \"") + graph_year_four + pynutil.insert("\"") + insert_space
        years_graph_two = pynutil.insert("year: \"") + graph_year_two + pynutil.insert("\"") + insert_space

        graph_dd_mm = days_graph + delete_separator + months_graph

        graph_mm_dd = months_graph + delete_separator + days_graph
        graph_mm_dd += pynutil.insert(" preserve_order: true ")

        graph_dd_mm_yyyy = days_graph + delete_separator + months_graph + delete_separator + years_graph

        graph_mm_dd_yyyy = months_graph + delete_separator + days_graph + delete_separator + years_graph
        graph_mm_dd_yyyy += pynutil.insert(" preserve_order: true ")

        graph_iso_yyyy_mm_dd = (
            years_graph + delete_separator + months_graph + delete_separator + days_graph
        )

        graph_dd_mm_yy = days_graph + delete_separator + months_graph + delete_separator + years_graph_two

        graph_mm_yyyy = months_graph + delete_separator + years_graph

        graph_year_only = pynutil.insert("year: \"") + graph_year + pynutil.insert("\" ")

        graph_era = pynutil.insert("era: \"") + era_tokens + pynutil.insert("\"") + insert_space

        graph_era_range = (
            pynutil.insert("era: \"")
            + graph_year_three_plus
            + range_sep
            + graph_year_three_plus
            + pynutil.insert("\"")
            + pynutil.insert(" preserve_order: true ")
        )

        century_digits = pynini.closure(NEMO_ALL_DIGIT, 1) + pynutil.delete("వ")
        graph_century = (
            pynutil.insert("era: \"")
            + (century_digits @ ordinal.graph)
            + insert_space
            + century_word_union
            + pynutil.insert("\" ")
        )

        graph_year_suffix = graph_era
        graph_year_text = pynutil.insert("era: \"") + graph_year + suffix_union + pynutil.insert("\"") + insert_space
        graph_year_prefix = pynutil.insert("era: \"") + prefix_union + insert_space + graph_year + pynutil.insert("\"")

        graph_year_range_suffix = (
            pynutil.insert("era: \"")
            + graph_year
            + range_sep
            + graph_year_two
            + suffix_union
            + pynutil.insert("\" ")
            + pynutil.insert(" preserve_order: true ")
        )

        final_graph = (
            pynutil.add_weight(graph_dd_mm, -0.001)
            | graph_mm_dd
            | pynutil.add_weight(graph_dd_mm_yyyy, -0.001)
            | graph_mm_dd_yyyy
            | graph_iso_yyyy_mm_dd
            | graph_dd_mm_yy
            | graph_mm_yyyy
            | graph_year_only
            | graph_year_suffix
            | graph_era_range
            | graph_century
            | graph_year_text
            | graph_year_prefix
            | graph_year_range_suffix
        )

        self.final_graph = final_graph.optimize()
        self.fst = self.add_tokens(self.final_graph)