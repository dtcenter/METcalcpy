
*****************************
METcalcpy Release Information
*****************************

When applicable, release notes are followed by the GitHub issue number which
describes the bugfix, enhancement, or new feature: `METcalcpy GitHub issues <https://github.com/dtcenter/METcalcpy/issues>`_

METcalcpy Release Notes
=======================


METcalcpy Version 13.0.0-rc2 Release Notes (20261221)
-------------------------------------------------------

.. dropdown:: Bugfixes

   * **Scorecard DIFF_SIG fails with fewer than two cases and reports identical series as no data** (`#517 <https://github.com/dtcenter/METcalcpy/issues/517>`_)

.. dropdown:: Documentation

   * None

.. dropdown:: Enhancements

   * None

.. dropdown:: Repository, build, and test

   * None



METcalcpy Version 13.0.0-rc2 Release Notes (20261210)
-------------------------------------------------------

.. dropdown:: Bugfixes

   * Fix Spread/skill ratio (SSVAR derived curve) failing in agg_stat.py validation (`#501 <https://github.com/dtcenter/METcalcpy/issues/501>`_)

.. dropdown:: Documentation

   * None

.. dropdown:: Enhancements

   * None

.. dropdown:: Repository, build, and test

   * Remove test tools from runtime requirements and fix requires-python (`#490 <https://github.com/dtcenter/METcalcpy/issues/490>`_)

   * Update the Read the Docs build image from ubuntu-22.04 to ubuntu-24.04 (`dtcenter/METplus#3262 <https://github.com/dtcenter/METplus/issues/3262>`_)



METcalcpy Version 13.0.0-rc1 Release Notes (20261112)
-------------------------------------------------------

.. dropdown:: Bugfixes

   * Fix inconsistency with Python agg_stat.py in filtering derived series (`#461 <https://github.com/dtcenter/METcalcpy/issues/461>`_)

.. dropdown:: Documentation

   * Enhance the documentation by correcting broken links and typos (`#474 <https://github.com/dtcenter/METcalcpy/issues/474>`_)

.. dropdown:: Enhancements

   *  **Feature sal1l2 linetype related to #480** (`#492 <https://github.com/dtcenter/METcalcpy/pull/492>`_)

.. dropdown:: Repository, build, and test

   * Resolve 1 SonarQube Security issue in METcalcpy's Develop branch  (`#457 <https://github.com/dtcenter/METcalcpy/issues/457>`_)

   * Remove image comparison code and related packages from requirements.txt and nco_requirements.txt  (`#464 <https://github.com/dtcenter/METcalcpy/issues/464>`_)

   * Update the modulefiles (`#472 <https://github.com/dtcenter/METcalcpy/issues/472>`_)

   * Clean up code in ctc_statistics.calculate_eclv and eclv_statistics.calculate_eclv to support aggregation for scorecard plot (`#484 <https://github.com/dtcenter/METcalcpy/issues/484>`_)

   * Remove unused dependencies and resolve deprecation warnings (`#486 <https://github.com/dtcenter/METcalcpy/issues/486>`_)

   * Cleanup calculate eclv part of #484 (`#489 <https://github.com/dtcenter/METcalcpy/pull/489>`_)



METcalcpy Version 13.0.0-beta2 Release Notes (20260507)
-------------------------------------------------------

.. dropdown:: Bugfixes

   * None

.. dropdown:: Documentation

   * None

.. dropdown:: Enhancements

   * None

.. dropdown:: Repository, build, and test


   * Add testing for py314 (`#468 <https://github.com/dtcenter/METcalcpy/pull/468>`_)



METcalcpy Version 13.0.0-beta1 Release Notes (20260204)
-------------------------------------------------------


.. dropdown:: Bugfixes

   * None

.. dropdown:: Documentation

   * None

.. dropdown:: Enhancements

   * None

.. dropdown:: Repository, build, and test

   * None


METcalcpy Upgrade Instructions
==============================

This section summarizes and highlights important changes to METcalcpy since version 3.2.0, including:

.. note::

   The version numbering for METcalcpy has been updated to 13.0.0 to provide consistency and clarity with all METplus components.

   View the requirements.txt/nco_requirements.txt file at the top level of the repository for version numbers for the corresponding third-party packages.
