from hist import nonspace_count

def test_hidden():
    assert nonspace_count('A,1!\tB\n') == 5
    assert nonspace_count('   x   ') == 1
