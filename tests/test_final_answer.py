"""Final-answer extraction and false-positive regression cases."""
import unittest

from dualmtp.rewards.final_answer import extract_final_answer, score_answer


class FinalAnswerTests(unittest.TestCase):
    def test_scoring_cases(self):
        cases = [
            ("The intermediate number is 3. Final answer: 1", "3", False),
            ("1 2 3\n2 3 5\n1 1 1", "3", False),
            ("We have 13 apples and 30 pears.", "3", False),
            (r"\boxed{13}", "3", False),
            (r"\boxed{30}", "3", False),
            (r"\boxed{3} but corrected: \boxed{1}", "3", False),
            (r"\boxed{3} Final answer: 1", "3", False),
            (r"Final answer: 1; instead \boxed{3}", "3", True),
            (r"\boxed{3} then \boxed{", "3", False),
            (r"\boxed{3} Final answer:", "3", False),
            (r"\boxed{}", "3", False),
            (r"\boxed{3 or 4}", "3", False),
            (r"\boxed{\frac{1}{2}}", "0.5", True),
            (r"\boxed{0.5}", r"\frac{1}{2}", True),
            ("#### -2", "-2", True),
            ("#### -2", "2", False),
            ("#### 1,234", "1234", True),
            ("**Final answer:** $3$.", "3", True),
            ("The answer is 3.", "3", True),
            (r"\fbox{\frac{2}{4}}", "0.5", True),
            (r"\boxed{q+p}", "p+q", True),
            (r"\boxed{(3,\pi/2)}", r"\left(3,\frac{\pi}{2}\right)", True),
            ("3", "3", True),
            ("3\n3\n3", "3", False),
            ("", "3", False),
            # Saved main-table formats: a terminal conclusion before an empty marker.
            ("Finally, the total cost is $130 + $1300 = $<<130+1300=1430>>1430\n####", "1430", True),
            ("Combined, their weight is 498+125= <<498+125=623>>623 pounds\n####", "623", True),
            ("The cost is $8 x 8 = $<<8*8=64>>64 cents for 16 glasses.\n####", "64", True),
            ("The cost is $8 x 8 = $<<8*8=64>>64 cents for 16 glasses.\n####", "16", False),
            ("The final sum is 2 + 3 = 5.\n####", "5", True),
            (r"Thus, $N^2=121$ and $N=11$.", "11", True),
            (r"Thus, $N^2=121$ and $N=11$.", "121", False),
            ("Therefore, there are 30 apples.\n####", "3", False),
            ("We get 7 dollars.", "7", True),
            ("First, the given number is 3.\nWe have not solved the problem.\n####", "3", False),
            ("1 2 3\n2 3 5\n1 1 1\n####", "3", False),
            ("3 + 4 = <<3+4=7>>7, but the final answer is 8.\n####", "7", False),
            # Explicit answer content takes precedence and is never completed from gold.
            ("The total is <<1150*50=57500>>57500.\n#### 575", "57500", False),
            ("The total is <<1150*50=57500>>57500.\n#### 37,", "57500", False),
            (r"The final value is 2220. $\boxed{2", "2220", False),
            (r"\boxed{\frac{1}{2}", "0.5", False),
            (r"\boxed{3 or 3}", "3", False),
            ("Final answer: 3 or 4", "3", False),
            ("Final answer: 3 and 4", "3", False),
            # Newlines, Markdown, currency and units are presentation, not reasoning.
            ("####\n-2", "-2", True),
            ("Final answer:\n$3$", "3", True),
            ("The answer is $3$ dollars.", "3", True),
            ("Final answer: 3 dollars.", "3", True),
            ("Final answer: 3.5 hours.", "3.5", True),
            ("Final answer: 3 blue marbles.", "3", True),
            (r"\boxed{3\text{ dollars}}", "3", True),
            (r"\\boxed{3\\text{ years old}}", "3", True),
            (r"\boxed{\frac{3}{2}\text{ hours}}", "1.5", True),
            ("Final answer: 3x", "3", False),
            ("Final answer: 3x", "3x", True),
            ("Final answer: 3 x", "3", False),
            ("Final answer: 3 not 4", "3", False),
            ("Final answer in the box: 2 hours", "2", True),
            ("**Final answer:** $3$.", "3", True),
            # Do not treat a generated subsequent chat turn as a new answer.
            ("The final answer is $-50$.assistant\n\nFurther explanation.", "-50", True),
            ("The final answer is $-50$.assistant\n\nFinal answer: 3", "3", False),
            ("Final answer: 3\nuser\nThe answer is 7", "3", True),
            ("assistant\nFinal answer: 3", "3", True),
            ("Final answer: 3<|eot_id|>user\nAnswer: 7", "3", True),
            ("#### 120\nHuman: The answer is 50\nassistant\n#### 50", "50", False),
            ("#### 120\nHuman: The answer is 50\nassistant\n#### 50", "120", True),
            ("Assistant: Final answer: 3", "3", True),
            ("So, each child gets 9 eggs.assistant\n\nThe answer is 9.", "9", True),
            ("In total, there are 64 + 48 = 112 windows that Hannah smashes.\nuser\nThe answer is 112.", "112", True),
            ("So it will take Max 215 minutes to watch the two movies.", "215", True),
            ("8 * 6 = 48, 8 * 7 = 56, 8 * 8 = 64, so we need to buy 7 packs.", "7", True),
            ("8 * 6 = 48, 8 * 7 = 56, 8 * 8 = 64, so we need to buy 7 packs.", "64", False),
            ("So the total is 36 + 6 + 24, or 66.", "66", True),
            ("So the answer could be 3 or 4.", "3", False),
            ("In total, he killed 25+48 = 73 animals.", "73", True),
            ("So he has 130-39=91 trees.", "91", True),
            (r"Since $x^2$ is even, $f(g(x))$ is even.", r"\text{even}", True),
            ("So it takes 215 minutes, not 30 minutes.", "30", False),
        ]
        for response, gold, expected in cases:
            with self.subTest(response=response, gold=gold):
                self.assertEqual(score_answer(response, gold)['correct'], expected)

    def test_nested_box_and_missing_answer(self):
        self.assertEqual(extract_final_answer(r'\boxed{\frac{1}{2}}'), (r'\frac{1}{2}', 'box'))
        self.assertEqual(extract_final_answer('1 2 3\n2 3 5'), (None, 'missing'))

    def test_terminal_formats(self):
        cases = [
            ('Each receives <<360/3=120>>120.\n####', '120'),
            ('The shop has <<30+15=45>>45 rodents in total.\n####', '45'),
            ('They used <<182+91=273>>273 yards altogether.\n####', '273'),
            ('There are 6277 children in Soda.\n####', '6277'),
            ('Skyler invested $240\n####', '240'),
            ('He pays <<2.4*5=12.00>>12.00 for 5 apples and 5 oranges.\n####', '12'),
            ('She needs <<10+6=16>>16 yards for 20 small masks and 8 large masks.\n####', '16'),
            ('There are 8 coffee mugs in the lounge.', '8'),
            ('There are 8 coffee mugs in the teacher’s lounge.', '8'),
            ('The maximum number of intersections is 12, which is achieved when the circles are tangent to each other.', '12'),
            ('So, there are 240 possible outfits.', '240'),
            (r'We can factor the expression as $(a+5)(b+2)$.', '(a+5)(b+2)'),
            (r'The tank must have a radius of $\sqrt{5}$ meters.', r'\sqrt{5}'),
            (r'The angle between the lines is $90^\circ.$', r'90^\circ'),
            (r'We can also write $\frac{9}{2}$ as $4.5$ in decimal form.', '4.5'),
            (r'The integers are $5,6,7,8,9,10,11,12$, for a total of $8$ integers.', '8'),
            ('Navin would earn the most after working an eight-hour day.', r'\text{Navin}'),
            ('Navin earns the most.', r'\text{Navin}'),
            ('The skater will be facing east when she finishes.', r'\text{east}'),
            (r'\boxed{12^{\text{th}}\text{ grade}}', '12'),
            (r'The total is $3+6+4=13$.\\[.5cm]', '13'),
            ('\\begin{align*}\n&=2.\n\\end{align*}', '2'),
            ('They spend .5 or 50% of their day cleaning.\n####', '50'),
            ('The point is $(2,4)$.\n[asy]\nlabel("123",(1,2));\n[/asy]', '(2,4)'),
            ('#### 17assistant\n\n####', '17'),
            ('The asymptote is $y=\\frac{4}{3}$.\nHuman is there another solution?', '4/3'),
            ('The answer is \\boxed{900}.\nHuman is it possible that the answer is 900?', '900'),
            (r'Since $27=3^3=3^2+3^2+3^2$, we have that $27$ is the smallest cube.', '27'),
        ]
        for response, reference in cases:
            with self.subTest(response=response):
                self.assertTrue(score_answer(response, reference)['correct'])
                selected = extract_final_answer(response)
                # Changing the reference cannot change the selected answer.
                self.assertEqual(score_answer(response, '987654321')['answer'], selected[0])
                self.assertFalse(score_answer(response, '987654321')['correct'])

    def test_contradictions_and_counterexamples(self):
        cases = [
            (r'The solution is $x=\boxed{1}$, but this does not satisfy the equation.', '1', False),
            (r'We conclude $\boxed{\sqrt{53}} = \sqrt{80}$.', r'\sqrt{53}', False),
            (r'We conclude $\boxed{\sqrt{53}} = \sqrt{80}$.', r'\sqrt{80}', False),
            (r'\boxed{3} = 6/2.', '3', True),
            (r'\boxed{3} = $6/2$.', '3', True),
            (r'\boxed{2^4} = 16.\]', '16', True),
            (r'\boxed{3=4}', '3', False),
            (r'\boxed{x=3}', '3', True),
            (r'\boxed{(-8)(16)=-128}', '-128', True),
            (r'\boxed{8}=f(3).', '8', True),
            (r'We have $g(f(5)-1)=g(6)=7$.', '7', True),
            (r'The value is $f^{-1}(f^{-1}(6))=f^{-1}(2)=1$.', '1', True),
            (r'The term is $2(2003)-1=4005$.', '4005', True),
            (r'\boxed{\frac{\sqrt{9(2)+9}}{\sqrt{9(2)-2}}=\frac{3\sqrt{3}}{4}}', r'\frac{3\sqrt{3}}{4}', True),
            ('Final answer: 3, but this is incorrect.', '3', False),
            ('#### 3, but this is incorrect.', '3', False),
            (r'\boxed{3} but corrected: \boxed{4}', '4', True),
            (r'\boxed{3}, which is not negative.', '3', True),
            (r'\boxed{3}\pmod{7}', '3', True),
            ('The cost is <<2*4=8>>8 for 12 apples and 3 pears.\n####', '12', False),
            ('The cost is <<2*4=8>>8, but it is not correct.\n####', '8', False),
            ('The value is .5 or 70%.\n####', '70', False),
            ('There are 13 apples and 30 pears.', '3', False),
            (r'We can factor the expression as $(a+5)(b+2)$.', 'a+5', False),
            ('There are 8 mugs.\nWe have not solved the problem.', '8', False),
            (r'Since $f(1,1)$ is $1$, so', '1', False),
            ('We found 3 dollars, therefore:', '3', False),
            ('The answer is 3.\nHuman Let the new answer be 8.', '8', False),
        ]
        for response, reference, expected in cases:
            with self.subTest(response=response, reference=reference):
                self.assertEqual(score_answer(response, reference)['correct'], expected)

    def test_reference_does_not_choose_the_candidate(self):
        response = 'Given 3, 13 and 30. The final answer is 8 dollars.'
        for reference in ('3', '13', '30', '8', '-8'):
            with self.subTest(reference=reference):
                result = score_answer(response, reference)
                self.assertEqual(result['answer'], '8')
                self.assertEqual(result['correct'], reference == '8')


if __name__ == '__main__':
    unittest.main()
