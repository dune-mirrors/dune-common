# SPDX-FileCopyrightInfo: Copyright © DUNE Project contributors, see file LICENSE.md in module root
# SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception

add_subdirectory("bash-completion")

# templates for bin/duneproject.py
install(DIRECTORY dune-common/templates
  DESTINATION ${CMAKE_INSTALL_DATADIR}/dune-common)
