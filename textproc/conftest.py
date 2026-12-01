# Shared pytest setup.
#
# Each test file sets its own TEXTPROC_CONFIG and defines its own server fixture
# (test_textproc_server.py: gen2 with config_latest.json,
#  test_textproc_server_gen1.py: gen1 with config_mvp3.json),
# since the servers read TEXTPROC_CONFIG when they are imported.
